import React, { Suspense, lazy, useEffect } from "react";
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

export const App: React.FC = () => {
  const activeTab = useAppStore((s) => s.activeTab);
  const initApp = useAppStore((s) => s.initApp);

  useEffect(() => {
    initApp();
  }, [initApp]);

  return (
    <Shell>
      <Suspense
        fallback={
          <div
            className="flex-1 flex items-center justify-center text-[var(--rf-text-muted)]"
            aria-busy="true"
          >
            <Loader2 className="w-5 h-5 animate-spin text-[var(--rf-accent)]" />
          </div>
        }
      >
        {(activeTab === "images" ||
          activeTab === "video" ||
          activeTab === "3d" ||
          activeTab === "audio") && <WorkspacePage workspace={activeTab} />}
        {activeTab === "gallery" && <GalleryPage />}
        {activeTab === "models" && <ModelsPage />}
        {activeTab === "chat" && <ChatPage />}
        {activeTab === "settings" && <SettingsPage />}
      </Suspense>
    </Shell>
  );
};

export default App;
