import React, { Suspense, lazy, useEffect } from "react";
import { Shell } from "@/components/Shell";
import { useAppStore } from "@/stores/useAppStore";

// Each page loads when it is first opened, so the window starts with only the
// shell and the active page instead of every screen.
const CreatePage = lazy(() =>
  import("@/pages/CreatePage").then((module) => ({ default: module.CreatePage }))
);
const EditorPage = lazy(() =>
  import("@/pages/EditorPage").then((module) => ({ default: module.EditorPage }))
);
const GalleryPage = lazy(() =>
  import("@/pages/GalleryPage").then((module) => ({ default: module.GalleryPage }))
);
const ModelsPage = lazy(() =>
  import("@/pages/ModelsPage").then((module) => ({ default: module.ModelsPage }))
);
const ChatPage = lazy(() =>
  import("@/pages/ChatPage").then((module) => ({ default: module.ChatPage }))
);
const SettingsPage = lazy(() =>
  import("@/pages/SettingsPage").then((module) => ({ default: module.SettingsPage }))
);

export const App: React.FC = () => {
  const activeTab = useAppStore((s) => s.activeTab);
  const initApp = useAppStore((s) => s.initApp);

  useEffect(() => {
    initApp();
  }, [initApp]);

  return (
    <Shell>
      <Suspense fallback={<div className="flex-1" aria-busy="true" />}>
        {activeTab === "create" && <CreatePage />}
        {activeTab === "editor" && <EditorPage />}
        {activeTab === "gallery" && <GalleryPage />}
        {activeTab === "models" && <ModelsPage />}
        {activeTab === "chat" && <ChatPage />}
        {activeTab === "settings" && <SettingsPage />}
      </Suspense>
    </Shell>
  );
};

export default App;
