import React, { Activity, Suspense, lazy, useEffect, useState } from "react";
import { PageErrorBoundary } from "@/components/ui/PageErrorBoundary";
import { useCloseQuestion } from "@/hooks/useCloseQuestion";
import { useWindowFullscreen } from "@/hooks/useWindowFullscreen";
import { useWindowProgress } from "@/hooks/useWindowProgress";
import { Loader2 } from "lucide-react";
import { Shell } from "@/components/Shell";
import { useAppStore } from "@/stores/useAppStore";

// Each page loads when it is first opened, so the window starts with only the
// shell and the active page instead of every screen.
const WorkspacePage = lazy(() =>
  import("@/pages/WorkspacePage").then((module) => ({ default: module.WorkspacePage })),
);
const GalleryPage = lazy(() =>
  import("@/pages/GalleryPage").then((module) => ({ default: module.GalleryPage })),
);
const ModelsPage = lazy(() =>
  import("@/pages/ModelsPage").then((module) => ({ default: module.ModelsPage })),
);
const ChatPage = lazy(() =>
  import("@/pages/ChatPage").then((module) => ({ default: module.ChatPage })),
);
const SettingsPage = lazy(() =>
  import("@/pages/SettingsPage").then((module) => ({ default: module.SettingsPage })),
);

const WORKSPACES = new Set(["images", "video", "3d", "audio"]);

function renderPage(page: string) {
  if (WORKSPACES.has(page)) {
    return <WorkspacePage workspace={page as "images" | "video" | "3d" | "audio"} />;
  }
  if (page === "gallery") return <GalleryPage />;
  if (page === "models") return <ModelsPage />;
  if (page === "chat") return <ChatPage />;
  if (page === "settings") return <SettingsPage />;
  return null;
}

const App: React.FC = () => {
  const activeTab = useAppStore((s) => s.activeTab);
  const initApp = useAppStore((s) => s.initApp);

  const [visited, setVisited] = useState<string[]>([activeTab]);
  if (!visited.includes(activeTab)) setVisited([...visited, activeTab]);

  // Media on a page that was just hidden stops playing.
  useEffect(() => {
    for (const media of document.querySelectorAll<HTMLMediaElement>(
      "[data-rf-page] video, [data-rf-page] audio",
    )) {
      if (!media.closest(`[data-rf-page="${activeTab}"]`) && !media.paused) media.pause();
    }
  }, [activeTab]);

  useEffect(() => {
    initApp();
  }, [initApp]);
  useWindowProgress();
  useWindowFullscreen();
  useCloseQuestion();

  return (
    <Shell>
      <Suspense
        fallback={
          <div
            className="flex-1 flex items-center justify-center text-[var(--rf-text-muted)]"
            aria-busy="true"
          >
            <Loader2 className="w-5 h-5 animate-spin text-[var(--rf-accent-text)]" />
          </div>
        }
      >
        {visited.map((page) => (
          // A page once opened stays alive while hidden: going to the Gallery and back
          // keeps the Editor's sources, mask, prompt and options. Its Effects (polling,
          // shortcuts) stop while it is hidden.
          <Activity key={page} mode={page === activeTab ? "visible" : "hidden"}>
            <div data-rf-page={page} className="contents">
              <PageErrorBoundary page={page}>{renderPage(page)}</PageErrorBoundary>
            </div>
          </Activity>
        ))}
      </Suspense>
    </Shell>
  );
};

export default App;
