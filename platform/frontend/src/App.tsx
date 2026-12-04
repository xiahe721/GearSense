import { useCallback, useEffect, useRef, useState } from "react";
import { Navigate, useLocation, useNavigate } from "react-router-dom";
import type {
  CustomCodeProposal,
  ImportProposal,
  PlanPatchProposal,
  Proposal,
  TrainingPlanProposal,
} from "./api/client";
import { ASSISTANT_HIDDEN_PAGES, nav, routeToPage, stepSuggestions } from "./app/navigation";
import type { Page } from "./app/navigation";
import { useSession } from "./app/useSession";
import { applyAppearance, readAppearance } from "./appearance";
import { AssistantPanel } from "./features/assistant/AssistantPanel";
import { AssistantProvider } from "./features/assistant/store";
import type { Plan } from "./pages/workflow/planTypes";
import { AdminPage } from "./pages/admin/AdminPage";
import { DashboardPage } from "./pages/dashboard/DashboardPage";
import { DatasetsPage } from "./pages/datasets/DatasetsPage";
import { DatasetImportWizard } from "./pages/import/DatasetImportWizard";
import { JobsPage } from "./pages/jobs/JobsPage";
import { LoginPage } from "./pages/login/LoginPage";
import { ModelsPage } from "./pages/models/ModelsPage";
import { PredictPage } from "./pages/predict/PredictPage";
import { ProfilePage } from "./pages/profile/ProfilePage";
import { WorkflowPage } from "./pages/workflow/WorkflowPage";
import { AppShell } from "./shell/AppShell";

function App() {
  const location = useLocation();
  const navigate = useNavigate();
  const { user, setUser, checkingSession, endSession } = useSession();
  const [appearance, setAppearance] = useState(readAppearance);
  const [drawerOpen, setDrawerOpen] = useState(false);
  const [drawerCollapsed, setDrawerCollapsed] = useState(false);
  const [isScrolled, setIsScrolled] = useState(false);
  const scrollRef = useRef<HTMLElement | null>(null);
  const appBarRef = useRef<HTMLElement | null>(null);
  const mobileAppBarRef = useRef<HTMLElement | null>(null);
  const viewportIsMobile = useRef(
    window.matchMedia("(max-width: 959px)").matches,
  );
  const [importDraftActive, setImportDraftActive] = useState(false);
  const [assistantUpload, setAssistantUpload] = useState<string | null>(null);
  const [assistantProposal, setAssistantProposal] =
    useState<ImportProposal | null>(null);
  const [assistantPlan, setAssistantPlan] =
    useState<TrainingPlanProposal | null>(null);
  const [assistantCode, setAssistantCode] =
    useState<CustomCodeProposal | null>(null);
  const [assistantPatch, setAssistantPatch] =
    useState<PlanPatchProposal | null>(null);
  const [assistantStep, setAssistantStep] = useState<string | undefined>(undefined);
  const [assistantDraft, setAssistantDraft] = useState<Plan | null>(null);
  const clearProposal = useCallback(() => setAssistantProposal(null), []);
  const handleAssistantContext = useCallback(
    (context: { step?: string; plan: Plan | null }) => {
      setAssistantStep(context.step);
      setAssistantDraft(context.plan);
    },
    [],
  );
  const clearPlan = useCallback(() => setAssistantPlan(null), []);
  const routePage = routeToPage(location.pathname);
  const page: Page =
    user &&
    ((routePage === "admin" && user.role !== "admin") ||
      (routePage === "workflow" && user.role === "viewer") ||
      (routePage === "dataset-import" && user.role === "viewer"))
      ? "dashboard"
      : routePage;
  const pageTitle = nav.find(([id]) => id === page)?.[1] ?? "概览";
  const assistantParams = new URLSearchParams(location.search);
  const assistantDataset = assistantParams.get("dataset") ?? undefined;
  const assistantJob = assistantParams.get("job") ?? undefined;
  const assistantVisible = !ASSISTANT_HIDDEN_PAGES.has(page);
  const applyProposal = useCallback(
    (proposal: Proposal) => {
      if (proposal.kind === "import_mapping") {
        setAssistantProposal(proposal);
        return;
      }
      if (proposal.kind === "custom_code") {
        setAssistantCode(proposal);
        return;
      }
      if (proposal.kind === "plan_patch") {
        setAssistantPatch(proposal);
        return;
      }
      if (proposal.kind !== "training_plan") return;
      setAssistantPlan(proposal);
      // Applied from a result page: take the user to the form it fills in.
      if (page !== "workflow") {
        navigate(
          `/workflow?dataset=${encodeURIComponent(proposal.plan.dataset_version_id)}`,
        );
      }
    },
    [navigate, page],
  );

  const applyKinds: Proposal["kind"][] =
    page === "dataset-import"
      ? ["import_mapping"]
      : page === "workflow"
        ? ["plan_patch", "custom_code", "training_plan"]
        : page === "jobs"
          ? ["training_plan"]
          : [];

  const assistantSuggestions =
    page === "dataset-import"
      ? ["帮我推断字段映射", "哪些列适合作为通道？"]
      : page === "workflow"
        ? stepSuggestions(assistantStep)
        : page === "jobs"
          ? assistantJob
            ? ["这次结果为什么不好？", "下一轮该怎么改？"]
            : ["有哪些数据集？"]
          : assistantDataset
            ? ["这个数据集的质量有什么问题？", "它能做什么？", "推荐一个训练配置"]
            : ["有哪些数据集？"];
  useEffect(() => {
    applyAppearance(appearance.theme, appearance.colorId);
  }, [appearance]);
  useEffect(() => {
    const scrollElement = scrollRef.current;
    if (!scrollElement) return;
    const updateScrollState = () => {
      const isMobile = window.matchMedia("(max-width: 959px)").matches;
      const appBar = isMobile ? mobileAppBarRef.current : appBarRef.current;
      if (!appBar) return;
      const title = scrollElement.querySelector<HTMLElement>(
        page === "dashboard" ? ".desktop-page-title" : ".page > .heading h2",
      );
      if (!title) {
        setIsScrolled(false);
        return;
      }
      const titleRect = title.getBoundingClientRect();
      const appBarBottom = appBar.getBoundingClientRect().bottom;
      const height = Math.max(titleRect.height, 1);
      const visibleHeight = Math.max(
        0,
        titleRect.bottom - Math.max(titleRect.top, appBarBottom),
      );
      const visibleRatio = Math.min(1, visibleHeight / height);
      title.style.opacity = String(visibleRatio);
      const titleIsCovered =
        titleRect.top < appBarBottom && visibleRatio <= 0.08;
      setIsScrolled((current) =>
        current === titleIsCovered ? current : titleIsCovered,
      );
    };
    scrollElement.addEventListener("scroll", updateScrollState, {
      passive: true,
    });
    window.addEventListener("scroll", updateScrollState, { passive: true });
    window.addEventListener("resize", updateScrollState);
    updateScrollState();
    return () => {
      scrollElement.removeEventListener("scroll", updateScrollState);
      window.removeEventListener("scroll", updateScrollState);
      window.removeEventListener("resize", updateScrollState);
    };
  }, [user, page]);
  useEffect(() => {
    const title = scrollRef.current?.querySelector<HTMLElement>(
      page === "dashboard" ? ".desktop-page-title" : ".page > .heading h2",
    );
    if (title) title.style.opacity = "1";
    if (window.matchMedia("(max-width: 959px)").matches) {
      window.scrollTo(0, 0);
    } else if (scrollRef.current) {
      scrollRef.current.scrollTop = 0;
    }
    setIsScrolled(false);
  }, [location.pathname, page]);
  useEffect(() => {
    const mediaQuery = window.matchMedia("(max-width: 959px)");
    const syncDrawerToViewport = () => {
      const isMobile = mediaQuery.matches;
      if (isMobile === viewportIsMobile.current) return;
      viewportIsMobile.current = isMobile;
      setDrawerOpen(false);
      if (isMobile) setDrawerCollapsed(false);
    };
    mediaQuery.addEventListener("change", syncDrawerToViewport);
    window.addEventListener("resize", syncDrawerToViewport);
    return () => {
      mediaQuery.removeEventListener("change", syncDrawerToViewport);
      window.removeEventListener("resize", syncDrawerToViewport);
    };
  }, []);
  useEffect(() => {
    if (!drawerOpen) return;
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") setDrawerOpen(false);
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [drawerOpen]);
  const isLoginRoute = location.pathname === "/login";
  if (checkingSession) {
    return (
      <main className="login">
        <mdui-circular-progress />
      </main>
    );
  }
  if (!user) {
    if (!isLoginRoute) return <Navigate to="/login" replace />;
    return (
      <LoginPage
        onLogin={(next) => {
          setUser(next);
          navigate("/", { replace: true });
        }}
      />
    );
  }
  if (isLoginRoute) return <Navigate to="/" replace />;
  // The auth guards above guarantee a user; keep the narrowed value for callbacks.
  const currentUser = user;
  function setPage(next: Page, skipImportPrompt = false) {
    if (
      !skipImportPrompt &&
      page === "dataset-import" &&
      next !== "dataset-import" &&
      importDraftActive
    ) {
      const leave = window.confirm(
        "当前数据集导入尚未完成，离开页面会丢失已上传文件和映射设置。确定离开吗？",
      );
      if (!leave) return;
      setImportDraftActive(false);
    }
    navigate(next === "dashboard" ? "/" : `/${next}`);
    if (window.matchMedia("(max-width: 959px)").matches) {
      setDrawerOpen(false);
    }
  }
  function logout() {
    endSession();
    navigate("/login", { replace: true });
  }
  function renderPage() {
    switch (page) {
      case "dashboard":
        return (
          <DashboardPage
            go={setPage}
            canTrain={currentUser.role !== "viewer"}
          />
        );
      case "datasets":
        return (
          <DatasetsPage
            user={currentUser}
            onImport={() => setPage("dataset-import")}
            onTrain={(datasetId, selection) => {
              const params = new URLSearchParams({ dataset: datasetId });
              selection.classes.forEach((value) =>
                params.append("class", value),
              );
              selection.groups.forEach((value) =>
                params.append("group", value),
              );
              if (Object.keys(selection.metadata).length) {
                params.set("meta", JSON.stringify(selection.metadata));
              }
              navigate(`/workflow?${params.toString()}`);
            }}
          />
        );
      case "dataset-import":
        return (
          <DatasetImportWizard
            user={currentUser}
            onBack={() => setPage("datasets")}
            onComplete={() => {
              setImportDraftActive(false);
              setPage("datasets", true);
            }}
            onDirtyChange={setImportDraftActive}
            onUploadChange={setAssistantUpload}
            appliedProposal={assistantProposal}
            onProposalApplied={clearProposal}
          />
        );
      case "workflow":
        return (
          <WorkflowPage
            onSubmitted={() => setPage("jobs")}
            appliedPlan={assistantPlan}
            onPlanApplied={clearPlan}
            onAssistantContext={handleAssistantContext}
            appliedCode={assistantCode}
            onCodeApplied={() => setAssistantCode(null)}
            appliedPatch={assistantPatch}
            onPatchApplied={() => setAssistantPatch(null)}
          />
        );
      case "jobs":
        return <JobsPage user={currentUser} />;
      case "models":
        return <ModelsPage user={currentUser} />;
      case "predict":
        return <PredictPage />;
      case "profile":
        return <ProfilePage user={currentUser} />;
      case "admin":
        return <AdminPage />;
      default:
        return (
          <DashboardPage
            go={setPage}
            canTrain={currentUser.role !== "viewer"}
          />
        );
    }
  }
  const assistant = assistantVisible ? (
    <AssistantPanel
      scope={{
        dataset: assistantDataset,
        job: assistantJob,
        upload: assistantUpload ?? undefined,
        step: page === "workflow" ? assistantStep : undefined,
      }}
      draft={page === "workflow" ? assistantDraft : null}
      requireDraft={page === "workflow"}
      suggestions={assistantSuggestions}
      onApplyProposal={applyKinds.length ? applyProposal : undefined}
      applyProposalKinds={applyKinds}
    />
  ) : undefined;

  return (
    <AssistantProvider>
      <AppShell
        user={currentUser}
      page={page}
      pageTitle={pageTitle}
      appearance={appearance}
      isScrolled={isScrolled}
      drawerOpen={drawerOpen}
      drawerCollapsed={drawerCollapsed}
      scrollRef={scrollRef}
      appBarRef={appBarRef}
      mobileAppBarRef={mobileAppBarRef}
      assistant={assistant}
      onNavigate={setPage}
      onLogout={logout}
      onColorChange={(colorId) =>
        setAppearance((current) => ({ ...current, colorId }))
      }
      onThemeChange={(theme) =>
        setAppearance((current) => ({ ...current, theme }))
      }
      onOpenDrawer={() => setDrawerOpen((open) => !open)}
      onCloseDrawer={() => setDrawerOpen(false)}
      onToggleCollapse={() => setDrawerCollapsed((collapsed) => !collapsed)}
    >
        {renderPage()}
      </AppShell>
    </AssistantProvider>
  );
}

export default App;
