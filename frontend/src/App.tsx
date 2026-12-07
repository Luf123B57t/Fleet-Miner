import { Navigate, Route, Routes } from "react-router-dom";
import { AppShell } from "./components/AppShell";
import { CreateRunPage } from "./pages/CreateRunPage";
import { RunStatusPage } from "./pages/RunStatusPage";
import { ReviewPage } from "./pages/ReviewPage";
import { ReviewHistoryPage } from "./pages/ReviewHistoryPage";
import { BatchPage } from "./pages/BatchPage";
import { LabelingPage } from "./pages/LabelingPage";
import { HistoryPage } from "./pages/HistoryPage";
import { DatasetsPage } from "./pages/DatasetsPage";
import { HelpPage } from "./pages/HelpPage";

function NotFoundPage() {
  return <section className="shell-page"><div className="empty-card"><h1>Không tìm thấy trang</h1><p>Đường dẫn này không thuộc Fleet Miner.</p></div></section>;
}

export default function App() { return <AppShell><Routes><Route path="/" element={<Navigate to="/history" replace />} /><Route path="/history" element={<HistoryPage />} /><Route path="/review" element={<ReviewHistoryPage />} /><Route path="/datasets" element={<DatasetsPage />} /><Route path="/help" element={<HelpPage />} /><Route path="/runs/new" element={<CreateRunPage />} /><Route path="/runs/:runId/review" element={<ReviewPage />} /><Route path="/runs/:runId/batch" element={<BatchPage />} /><Route path="/runs/:runId" element={<RunStatusPage />} /><Route path="/labeling" element={<LabelingPage />} /><Route path="*" element={<NotFoundPage />} /></Routes></AppShell>; }
