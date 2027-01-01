"""Job-local channels and conservative ownership for actual worker callers."""

import sys
import threading
import uuid
from collections import OrderedDict, deque
from collections.abc import MutableMapping
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from functools import wraps

_CURRENT = ContextVar("rf_current_job", default=None)
_REQUEST_OWNER = ContextVar("rf_request_owner", default=None)


def current_job():
    return _CURRENT.get()


def chat_operation(function):
    """Lazy worker boundary, safe while the pipeline registry is being imported."""

    @wraps(function)
    def run(*args, **kwargs):
        from ruinedfooocus.app.async_worker import chat_stage

        with chat_stage():
            return function(*args, **kwargs)

    return run


def current_owner():
    """Use authenticated UI/API request context, never an owner supplied in job JSON."""
    job = current_job()
    if job is not None:
        return job.owner
    return _REQUEST_OWNER.get()


@dataclass(frozen=True)
class JobIdentity:
    task_id: int
    token: str
    owner: tuple


@dataclass
class WorkItem:
    identity: JobIdentity
    cancelled: threading.Event
    # Set while the user has paused the job: it waits at its next step, models loaded.
    paused: threading.Event = field(default_factory=threading.Event)
    state: dict = field(default_factory=dict)
    events: deque = field(default_factory=deque)
    terminal: bool = False
    started: bool = False
    finished: bool = False
    preparation: object = None
    external: object = None
    on_finish: object = None

    @property
    def task_id(self):
        return self.identity.task_id

    @property
    def owner(self):
        return self.identity.owner

    def check(self):
        if self.cancelled.is_set():
            raise CancelledError("This job was cancelled")

    def wait_while_paused(self, poll=0.25):
        """Block while the user has the job paused; cancelling ends the wait."""
        while self.paused.is_set() and not self.cancelled.is_set():
            self.cancelled.wait(poll)


class JobRegistry:
    """Bounded submissions with private channels; terminal events release once."""

    def __init__(self, capacity=32, retained=128, channel_capacity=64):
        self.capacity, self.retained, self.channel_capacity = capacity, retained, channel_capacity
        self.condition = threading.Condition(threading.RLock())
        self.jobs = OrderedDict()
        self.ready = deque()
        self.sequence = 0
        # Called with (task_id, flag, product, owner) for a job the registry ends
        # itself (cancelled before it ran, failed by a dying worker), so the routes'
        # job records and the UI hear of it as they do of the worker's results.
        self.announce = None

    def _end(self, item, flag, product):
        """Inside the lock: publish ``product`` as the job's last result and finish it.
        Returns the event to announce once the lock is released."""
        event = None
        if self.publish(item.task_id, "results", product):
            event = (item.task_id, flag, product, item.owner)
        self.finish(item)
        return event

    def _tell(self, *events):
        """Outside the lock: hand registry-ended jobs to the listeners."""
        hook = self.announce
        if hook is None:
            return
        for event in events:
            if event is None:
                continue
            try:
                hook(*event)
            except Exception:  # A listener's failure never stops the queue.
                pass

    def create(self, *, owner=None, cancelled=None):
        with self.condition:
            if sum(not item.finished for item in self.jobs.values()) >= self.capacity:
                raise RuntimeError("Compute queue is full; retry when a job finishes")
            self.sequence += 1
            identity = JobIdentity(
                self.sequence,
                uuid.uuid4().hex,
                owner or current_owner() or ("internal", uuid.uuid4().hex),
            )
            item = WorkItem(identity, cancelled if cancelled is not None else threading.Event())
            self.jobs[item.task_id] = item
            self._prune()
            return item

    def _prune(self):
        while len(self.jobs) > self.retained:
            key = next((key for key, item in self.jobs.items() if item.finished), None)
            if key is None:
                break
            self.jobs.pop(key)

    def computing(self):
        """Whether a job runs or is about to. One that still downloads its files, for hours
        perhaps, needs no model in VRAM yet."""
        with self.condition:
            waiting = {id(item) for item, _ in self.ready}
            return any(
                not item.finished
                and (
                    item.started
                    or item.preparation is None
                    or item.preparation.done()
                    or id(item) in waiting
                )
                for item in self.jobs.values()
            )

    def get(self, task_id, *, owner=None, trusted=False):
        with self.condition:
            item = self.jobs.get(task_id)
            if item is None:
                raise ValueError("The requested job is no longer available")
            observed = current_owner() if owner is None else owner
            if (
                not trusted
                and observed != item.owner
                and not (observed is None and item.owner[0] == "internal")
            ):
                raise PermissionError("This job belongs to a different session")
            return item

    def enqueue(self, item, data):
        with self.condition:
            if item.finished:
                return False
            if not item.cancelled.is_set():
                self.ready.append((item, data))
                self.condition.notify_all()
                return True
            event = self._end(
                item, "cancelled", {"error": "The operation was stopped. You can retry."}
            )
        self._tell(event)
        return False

    def take(self, timeout=0.25):
        with self.condition:
            if not self.ready:
                self.condition.wait(timeout)
            if not self.ready:
                return None
            item, data = self.ready.popleft()
            item.started = True
            return item, data

    def publish(self, task_id, flag, product):
        with self.condition:
            item = self.jobs.get(task_id)
            if item is None or item.terminal:
                return False
            if flag == "audio_chunk":
                # Sound goes to the page through the listeners. Nobody reads it here, and the
                # last jobs are kept: their WAVs would stay in RAM.
                return True
            if flag in ("preview", "download", "reasoning"):
                item.events = deque(event for event in item.events if event[0] != flag)
            while len(item.events) >= self.channel_capacity:
                item.events.popleft()
            item.events.append((flag, product))
            if flag == "results":
                item.terminal = True
            self.condition.notify_all()
            return True

    def result(self, task_id, *, owner=None, timeout=0.25):
        item = self.get(task_id, owner=owner)
        with self.condition:
            if not item.events:
                self.condition.wait(timeout)
            if item.events:
                return item.events.popleft()
            if item.finished:
                raise RuntimeError("The job ended without another result")
            return None

    def cancel(self, task_id=None, *, owner=None):
        observed = current_owner() if owner is None else owner
        with self.condition:
            if task_id is None:
                matches = [
                    item
                    for item in self.jobs.values()
                    if item.owner == observed and not item.finished
                ]
                if observed is None or not matches:
                    return False
                active = [item for item in matches if item.started]
                item = (active or matches)[-1]
            else:
                item = self.get(task_id, owner=owner)
            if item.finished or item.terminal:
                # Already done: its result stands (a late Stop must not turn a
                # completed job into a cancelled one).
                return False
            item.cancelled.set()
            if item.preparation is not None:
                item.preparation.cancel()
            event = None
            if not item.started:
                self.ready = deque(entry for entry in self.ready if entry[0] is not item)
                event = self._end(
                    item, "cancelled", {"error": "The operation was stopped. You can retry."}
                )
            self.condition.notify_all()
        self._tell(event)
        return True

    def pause(self, task_id, *, owner=None, paused=True):
        """Pause or resume a job; False when it is unknown, another session's or done."""
        with self.condition:
            try:
                item = self.get(task_id, owner=owner)
            except (ValueError, PermissionError):
                return False
            if item.finished or item.cancelled.is_set():
                return False
            if paused:
                item.paused.set()
            else:
                item.paused.clear()
            self.condition.notify_all()
            return True

    def cancel_owner(self, prefix):
        with self.condition:
            matching = [
                item
                for item in self.jobs.values()
                if not item.finished and item.owner[: len(prefix)] == prefix
            ]
        for item in matching:
            self.cancel(item.task_id, owner=item.owner)
        return len(matching)

    def finish(self, item):
        with self.condition:
            if item.finished:
                return False
            item.finished = True
            item.state.pop("preview_grid", None)
            if item.on_finish is not None:
                item.on_finish()
                item.on_finish = None
            item.preparation = None
            item.external = None
            self.condition.notify_all()
            self._prune()
            return True

    def fail_ready(self, message):
        """A worker death fails stranded admitted jobs; future submissions can restart."""
        with self.condition:
            stranded = list(self.ready)
            self.ready.clear()
        for item, _ in stranded:
            if item.external is not None:
                item.external.fail(message)
            with self.condition:
                event = self._end(item, "results", {"error": message})
            self._tell(event)


class FairAdmission:
    """Fair per-resource exclusion, reentrant only for the same immutable job."""

    def __init__(self, capacity=32):
        self.capacity = capacity
        self.condition = threading.Condition(threading.RLock())
        self.waiters = deque()
        self.held = {}

    @contextmanager
    def lease(self, item, resources=("compute:shared",), *, on_wait=None):
        resources = frozenset(resources)
        ticket = (object(), item.identity.token, resources)
        acquired = False
        with self.condition:
            if len(self.waiters) >= self.capacity:
                raise RuntimeError("Resource admission queue is full")
            self.waiters.append(ticket)
            try:
                while True:
                    item.check()
                    earlier = list(self.waiters)[: list(self.waiters).index(ticket)]
                    owned = all(
                        key not in self.held or self.held[key][0] == item.identity.token
                        for key in resources
                    )
                    already_owned = {
                        key for key, value in self.held.items() if value[0] == item.identity.token
                    }
                    if already_owned and not owned:
                        raise RuntimeError(
                            "A compound stage cannot wait for another owner while holding resources"
                        )
                    fresh = {key for key in resources if key not in self.held}
                    fair = not any(
                        old[1] != item.identity.token
                        and old[2] & fresh
                        and not old[2] & already_owned
                        for old in earlier
                    )
                    if owned and fair:
                        self.waiters.remove(ticket)
                        for key in resources:
                            _, count = self.held.get(key, (item.identity.token, 0))
                            self.held[key] = (item.identity.token, count + 1)
                        acquired = True
                        break
                    if on_wait:
                        on_wait()
                    self.condition.wait(0.1)
            finally:
                if not acquired:
                    self.waiters.remove(ticket)
                    self.condition.notify_all()
        try:
            yield
        finally:
            with self.condition:
                for key in resources:
                    token, count = self.held[key]
                    if count == 1:
                        self.held.pop(key)
                    else:
                        self.held[key] = (token, count - 1)
                self.condition.notify_all()


registry = JobRegistry()
admission = FairAdmission()
_PIPELINES = {}
_RESIDENT = None
_SERVICE = ContextVar("rf_current_service", default=None)


@contextmanager
def job_scope(item):
    token = _CURRENT.set(item)
    try:
        yield item
    finally:
        _CURRENT.reset(token)


def current_service():
    """The service whose models the running job may keep loaded, or None."""
    return _SERVICE.get()


def service_pipeline(service):
    return _PIPELINES.get(service)


class OwnershipError(PermissionError):
    pass


def require_compute_owner():
    item = current_job()
    with admission.condition:
        held = admission.held.get("compute:shared")
        if item is None or held is None or held[0] != item.identity.token:
            raise OwnershipError(
                "This native operation requires an admitted owning job; no other service was released"
            )
    item.check()
    return item


def remember_pipeline(pipeline):
    service = _SERVICE.get()
    if service is not None:
        _PIPELINES[service] = pipeline


def _release_native():
    module = sys.modules.get("comfy.model_management")
    if module is not None:
        from ruinedfooocus.backends.comfy.native_step import end_native_step

        end_native_step()
        module.unload_all_models()
        # Dynamic VRAM (aimdo) keeps per-stream cast buffers that grow with the
        # largest weight cast; ComfyUI's own executor drops them after each prompt,
        # RF's runner does not. Unloaded models' VBARs are freed only once their
        # reference cycles are collected.
        reset = getattr(module, "reset_cast_buffers", None)
        if callable(reset):
            try:
                reset()
            except Exception as error:
                print(f"[Resources] Could not reset ComfyUI cast buffers: {error}")
        import gc

        gc.collect()
        module.soft_empty_cache()


def release_audio_runtime() -> bool:
    """Stop audio.cpp's server, whose model keeps its VRAM between jobs. Not while a
    job is using it. True when a running server was stopped."""
    server = sys.modules.get("ruinedfooocus.backends.audiocpp.server")
    if server is None or not server.running() or server.busy():
        return False  # Never started in this process, already stopped, or in use.
    server.stop()
    return True


def release_chat_runtime() -> bool:
    """Unload the chat model (llama.cpp's server). True when one was loaded."""
    candidates = [_PIPELINES.get("chat")]
    state = getattr(sys.modules.get("ruinedfooocus.app.state"), "state", None)
    if state is not None:
        candidates.append(state.get("pipeline"))
    unloaded = False
    for selected in {id(item): item for item in candidates if item is not None}.values():
        if "llama" in getattr(selected, "pipeline_type", ()) and selected.llm is not None:
            selected.unload()
            unloaded = True
    return unloaded


def _release_service(service):
    selected = _PIPELINES.get(service)
    if service == "chat":
        if selected is not None:
            selected.unload()
    elif service in ("image", "upscale", "caption"):
        _release_native()
        if service == "image":
            # audio.cpp jobs run in the image service; its server holds VRAM too.
            release_audio_runtime()


# Services a nested job must not release: their models were found to fit beside it.
_KEPT = ContextVar("rf_kept_services", default=frozenset())


@contextmanager
def keep_loaded(service):
    """Jobs started inside leave this service's models in VRAM."""
    token = _KEPT.set(_KEPT.get() | {service})
    try:
        yield
    finally:
        _KEPT.reset(token)


def _stopped_by_user(error):
    """Whether a stage ended by Stop, not by a fault. ComfyUI's interrupt is a
    BaseException of its own; its module is not imported here only to name it."""
    return (
        isinstance(error, CancelledError) or type(error).__name__ == "InterruptProcessingException"
    )


@contextmanager
def service_scope(service, state, *, item=None):
    """Actual callers share one conservative compute domain, including nested stages.

    Resource-specific admission is ready for separately qualified isolated lanes;
    production heavy compute remains serialized instead of assuming VRAM headroom.
    """
    global _RESIDENT
    item = item or current_job()
    if item is None:
        raise RuntimeError("Compute requires an owned job context")
    with admission.lease(item, ("compute:shared", "service:" + service)):
        previous_service = _SERVICE.get()
        previous_pipeline = state.get("pipeline")
        if _RESIDENT is not None and _RESIDENT != service:
            from ruinedfooocus.features.image_processing.auxiliary_resources import release_except

            release_except()
            if _RESIDENT not in _KEPT.get():
                _release_service(_RESIDENT)
        _RESIDENT = service
        state["pipeline"] = _PIPELINES.get(service)
        token = _SERVICE.set(service)
        failed = False
        try:
            yield
        except BaseException as error:
            if service == "chat" and _stopped_by_user(error):
                # A stopped reply leaves a sound model: loading it again takes up to half
                # a minute. A load that was stopped has already cleaned up after itself.
                _RESIDENT = service  # A nested stage that was stopped cleared it.
                raise
            failed = True
            try:
                _release_service(service)
            finally:
                _PIPELINES.pop(service, None)
                _RESIDENT = None
            raise
        finally:
            selected = state.get("pipeline")
            if selected is not None and not failed:
                _PIPELINES[service] = selected
            _SERVICE.reset(token)
            if previous_service is not None:
                if previous_service != service and _RESIDENT == service:
                    from ruinedfooocus.features.image_processing.auxiliary_resources import (
                        release_except,
                    )

                    release_except()
                    _release_service(service)
                    _RESIDENT = previous_service
                state["pipeline"] = previous_pipeline


class ComputeBusy(RuntimeError):
    """A job is running, paused or waiting: its models stay loaded."""


def _clear_utility_models(selected):
    """Drop the models a utility pipeline keeps for its next job."""
    kinds = getattr(selected, "pipeline_type", ())
    if "upscale" in kinds:
        selected.upscaler_model = selected.upscaler_file_signature = None
    if "native_vision" in kinds:
        from ruinedfooocus.features.image_processing.native_seedvr2 import (
            clear_model as clear_seedvr2,
        )
        from ruinedfooocus.features.image_processing.native_vision import clear_model

        clear_model(selected)
        clear_seedvr2(selected)
    if "depth_utility" in kinds:
        from ruinedfooocus.features.image_processing import still_image_utilities

        still_image_utilities.clear_model(selected)
    if getattr(selected, "_native_background", None) is not None:
        # Any pipeline keeps one: a prompt that asks for a transparent background needs it.
        from ruinedfooocus.features.image_processing import native_background

        native_background.clear_model(selected)


def _release_image_models():
    """ComfyUI's models and cached node outputs, and the utility models that the current
    and each remembered pipeline keep: after a chat turn the current one is Chat's. True
    when ComfyUI was loaded."""
    state = getattr(sys.modules.get("ruinedfooocus.app.state"), "state", None)
    kept = [*_PIPELINES.values(), state.get("pipeline") if state is not None else None]
    for selected in {id(one): one for one in kept if one is not None}.values():
        _clear_utility_models(selected)
    if sys.modules.get("comfy.model_management") is None:
        return False
    _release_native()
    runner = sys.modules.get("ruinedfooocus.backends.comfy.workflow_runner")
    if runner is not None:
        runner.release()  # Also drops cached node outputs that hold tensors.
    return True


@contextmanager
def _idle_compute():
    """Hold the compute domain while nothing uses it. ComputeBusy while a job holds or
    waits for it: a running or paused job keeps its models."""
    with admission.condition:
        if admission.held.get("compute:shared") is not None or admission.waiters:
            raise ComputeBusy("A job is running; free GPU memory when it finishes.")
    item = WorkItem(
        JobIdentity(0, uuid.uuid4().hex, ("internal", "release-all")), threading.Event()
    )

    def refuse():  # A job took the domain between the check and the lease.
        raise ComputeBusy("A job is running; free GPU memory when it finishes.")

    with admission.lease(item, ("compute:shared",), on_wait=refuse):
        yield


def release_idle_chat() -> bool:
    """Unload the chat model when no job runs; the next message loads it again."""
    with _idle_compute():
        return release_chat_runtime()


def release_all() -> list[str]:
    """Free GPU memory of every runtime: the chat model (llama.cpp), audio.cpp,
    ComfyUI's models and auxiliary models. Refused (ComputeBusy) while a job runs.
    Returns the names of what was released."""
    import gc

    global _RESIDENT
    released = []
    with _idle_compute():
        audio = sys.modules.get("ruinedfooocus.backends.audiocpp.server")
        if audio is not None and audio.running() and audio.busy():
            raise ComputeBusy("audio.cpp is in use; free GPU memory when it finishes.")
        if release_chat_runtime():
            released.append("chat")
        if release_audio_runtime():
            released.append("audio.cpp")
        if _release_image_models():
            released.append("comfy")
        from ruinedfooocus.features.image_processing import auxiliary_resources

        try:
            if len(auxiliary_resources._resources):
                auxiliary_resources.release_except()
                released.append("auxiliary")
        except RuntimeError as error:
            raise ComputeBusy(str(error)) from error
        _RESIDENT = None
        gc.collect()
        native = sys.modules.get("comfy.model_management")
        if native is not None:
            # What only the collector let go (3.2 GB after a 3D model) is still PyTorch's.
            native.soft_empty_cache()
            worker_memory.freed.set()
    return released


def cleanup_interrupt(item):
    """Only the owner of native cancellation may reset the native global flag."""
    with registry.condition:
        if item.state.get("native_interrupt") and current_job() is not item:
            raise OwnershipError("Only the active job may clear its native interrupt state")
        if item.state.pop("native_interrupt", False):
            module = sys.modules.get("comfy.model_management")
            if module is not None:
                module.interrupt_current_processing(False)


class WorkerMemory:
    """RAM that the worker's jobs used and another thread freed. PyTorch's allocator
    (mimalloc) keeps such blocks for the thread that took them, until that one has allocated
    often enough: 5.5 GB after a 3D model, held until the next job."""

    # Blocks of each size, in numbers: one large block freed nothing.
    SIZES = (1, 8, 64, 500, 3000, 20000, 90000)

    def __init__(self):
        self.freed = threading.Event()

    def hand_back(self):
        """On the worker's thread, between jobs."""
        torch = sys.modules.get("torch")
        if self.freed.is_set() and torch is not None:
            self.freed.clear()
            blocks = [torch.empty(size) for size in self.SIZES for _ in range(300)]
            del blocks


worker_memory = WorkerMemory()


class RuntimeState(MutableMapping):
    """Keep per-job preview/cancellation state out of the process-wide UI map."""

    SCOPED = frozenset(
        ("preview_grid", "preview_count", "preview_total", "interrupted", "last_image")
    )

    def __init__(self, initial):
        self.global_state = dict(initial)
        self.owners = OrderedDict()
        self._owners_lock = threading.RLock()

    def _mapping(self, key):
        if key not in self.SCOPED:
            return self.global_state
        job = current_job()
        owner = job.owner if job is not None else current_owner()
        if owner is None:
            return self.global_state
        with self._owners_lock:
            if job is not None:
                mapping = job.state
                self.owners[owner] = mapping
            else:
                mapping = self.owners.setdefault(owner, {})
            while len(self.owners) > 256:
                self.owners.popitem(last=False)
            return mapping

    def __getitem__(self, key):
        return self._mapping(key)[key]

    def __setitem__(self, key, value):
        self._mapping(key)[key] = value

    def __delitem__(self, key):
        del self._mapping(key)[key]

    def __iter__(self):
        return iter(set(self.global_state) | set(self._mapping("interrupted")))

    def __len__(self):
        return len(set(iter(self)))
