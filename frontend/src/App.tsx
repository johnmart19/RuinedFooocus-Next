import React, { useEffect } from "react";
import { Shell } from "@/components/Shell";
import { CreatePage } from "@/pages/CreatePage";
import { EditorPage } from "@/pages/EditorPage";
import { GalleryPage } from "@/pages/GalleryPage";
import { ModelsPage } from "@/pages/ModelsPage";
import { ChatPage } from "@/pages/ChatPage";
import { SettingsPage } from "@/pages/SettingsPage";
import { useAppStore } from "@/stores/useAppStore";

export const App: React.FC = () => {
  const activeTab = useAppStore((s) => s.activeTab);
  const initApp = useAppStore((s) => s.initApp);

  useEffect(() => {
    initApp();
  }, [initApp]);

  return (
    <Shell>
      {activeTab === "create" && <CreatePage />}
      {activeTab === "editor" && <EditorPage />}
      {activeTab === "gallery" && <GalleryPage />}
      {activeTab === "models" && <ModelsPage />}
      {activeTab === "chat" && <ChatPage />}
      {activeTab === "settings" && <SettingsPage />}
    </Shell>
  );
};

export default App;
