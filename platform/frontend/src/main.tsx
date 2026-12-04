import React from "react";
import { createRoot } from "react-dom/client";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { BrowserRouter } from "react-router-dom";
import App from "./App";
import "mdui";
import "mdui/mdui.css";
import { initializeAppearance } from "./appearance";
import "@mdui/icons/account-circle.js";
import "@mdui/icons/add.js";
import "@mdui/icons/arrow-back.js";
import "@mdui/icons/arrow-forward.js";
import "@mdui/icons/admin-panel-settings.js";
import "@mdui/icons/analytics.js";
import "@mdui/icons/archive.js";
import "@mdui/icons/auto-awesome.js";
import "@mdui/icons/menu-book--outlined.js";
import "@mdui/icons/brightness-auto.js";
import "@mdui/icons/cancel.js";
import "@mdui/icons/check.js";
import "@mdui/icons/check-circle.js";
import "@mdui/icons/dashboard.js";
import "@mdui/icons/folder-open.js";
import "@mdui/icons/login.js";
import "@mdui/icons/light-mode.js";
import "@mdui/icons/logout.js";
import "@mdui/icons/menu.js";
import "@mdui/icons/model-training.js";
import "@mdui/icons/monitor-heart.js";
import "@mdui/icons/open-in-new.js";
import "@mdui/icons/palette.js";
import "@mdui/icons/person.js";
import "@mdui/icons/play-arrow.js";
import "@mdui/icons/refresh.js";
import "@mdui/icons/storage.js";
import "@mdui/icons/upload.js";
import "@mdui/icons/dark-mode.js";
import "./styles.css";

initializeAppearance();

createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <QueryClientProvider client={new QueryClient()}>
      <BrowserRouter>
        <App />
      </BrowserRouter>
    </QueryClientProvider>
  </React.StrictMode>,
);
