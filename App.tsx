import { useState, useEffect, useCallback } from 'react';
import { Loader2 } from 'lucide-react';
import Sidebar from './components/Sidebar';
import TopBar from './components/TopBar';
import OverviewView from './components/OverviewView';
import DocumentsView from './components/DocumentsView';
import ChatView from './components/ChatView';
import HistoryView from './components/HistoryView';
import SettingsView from './components/SettingsView';
import { fetchBootstrap, saveSettings } from './lib/api';
import type {
  ChatThread,
  CorpusStats,
  HistoryEntry,
  NavSection,
  RAGSettings,
  ResearchDocument,
} from './types/rag';

const EMPTY_STATS: CorpusStats = {
  documentCount: 0,
  totalChunks: 0,
  embeddedChunks: 0,
  queryCount: 0,
  summaryCount: 0,
  avgCitations: 0,
  totalSizeBytes: 0,
};

const DEFAULT_SETTINGS: RAGSettings = {
  chunkSize: 750,
  chunkOverlap: 120,
  topK: 5,
  similarityThreshold: 0.12,
  retrievalMode: 'hybrid',
  model: 'gemini-helium',
  thinkingLevel: 'low',
  citationStrictness: 'strict',
  summaryLength: 'concise',
  theme: 'dark',
};

export default function App() {
  const [loading, setLoading] = useState(true);
  const [bootError, setBootError] = useState<string | null>(null);

  const [activeSection, setActiveSection] = useState<NavSection>('dashboard');
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const [documents, setDocuments] = useState<ResearchDocument[]>([]);
  const [stats, setStats] = useState<CorpusStats>(EMPTY_STATS);
  const [threads, setThreads] = useState<ChatThread[]>([]);
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [settings, setSettings] = useState<RAGSettings>(DEFAULT_SETTINGS);

  const [activeThreadId, setActiveThreadId] = useState<string | null>(null);
  const [initialChatScope, setInitialChatScope] = useState<string[]>([]);
  const [initialInspect, setInitialInspect] = useState<{
    docId: string;
    mode: 'summary' | 'chunks';
  } | null>(null);
  const [uploadTriggerCount, setUploadTriggerCount] = useState(0);

  // Sync Tailwind v4 .dark class on <html>
  useEffect(() => {
    const root = document.documentElement;
    if (settings.theme === 'dark') {
      root.classList.add('dark');
    } else {
      root.classList.remove('dark');
    }
  }, [settings.theme]);

  useEffect(() => {
    let mounted = true;
    fetchBootstrap()
      .then((data) => {
        if (!mounted) return;
        setDocuments(data.documents);
        setStats(data.stats);
        setThreads(data.threads);
        setHistory(data.history);
        setSettings(data.settings);
        setActiveThreadId(data.threads[0]?.id ?? null);
      })
      .catch((err) => {
        if (!mounted) return;
        setBootError(err instanceof Error ? err.message : 'Unable to load workspace.');
      })
      .finally(() => {
        if (mounted) setLoading(false);
      });
    return () => {
      mounted = false;
    };
  }, []);

  const handleToggleTheme = useCallback(() => {
    const nextTheme: RAGSettings['theme'] = settings.theme === 'dark' ? 'light' : 'dark';
    setSettings((prev) => ({ ...prev, theme: nextTheme }));
    void saveSettings({ theme: nextTheme }).catch(() => {
      // Keep local preference active even if network fails
    });
  }, [settings.theme]);

  const handleOpenUpload = useCallback(() => {
    setActiveSection('documents');
    setUploadTriggerCount((prev) => prev + 1);
  }, []);

  const handleInspectDocument = useCallback(
    (docId: string, mode: 'summary' | 'chunks' = 'summary') => {
      setInitialInspect({ docId, mode });
      setActiveSection('documents');
    },
    []
  );

  const handleAskDocument = useCallback((docId: string) => {
    setInitialChatScope([docId]);
    setActiveThreadId(null);
    setActiveSection('chat');
  }, []);

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center bg-[#0a0a0a] text-white">
        <div className="flex items-center gap-3 text-sm font-mono">
          <Loader2 className="h-4 w-4 animate-spin text-[#ffd400]" />
          <span>Loading Vellum workspace…</span>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen flex bg-[#f5f5f2] dark:bg-[#0a0a0a] text-[#0a0a0a] dark:text-white">
      <Sidebar
        activeSection={activeSection}
        onSelectSection={setActiveSection}
        documentCount={documents.length}
        threadCount={threads.length}
        mobileOpen={mobileMenuOpen}
        onCloseMobile={() => setMobileMenuOpen(false)}
      />

      <div className="flex-1 flex flex-col min-w-0">
        <TopBar
          activeSection={activeSection}
          theme={settings.theme}
          onToggleTheme={handleToggleTheme}
          onOpenMobileMenu={() => setMobileMenuOpen(true)}
          onOpenUpload={handleOpenUpload}
        />

        <main className="flex-1 p-5 sm:p-6 lg:p-8">
          {bootError && (
            <div className="mx-auto max-w-[1280px] mb-6 border border-[#0a0a0a] dark:border-[#ffd400] bg-[#ffd400]/20 dark:bg-[#ffd400]/10 px-4 py-3 text-sm text-[#0a0a0a] dark:text-[#ffd400]">
              {bootError}
            </div>
          )}

          {activeSection === 'dashboard' && (
            <OverviewView
              documents={documents}
              stats={stats}
              onNavigate={setActiveSection}
              onInspectDocument={handleInspectDocument}
              onAskDocument={handleAskDocument}
              onHistoryUpdated={(nextHistory, nextStats) => {
                setHistory(nextHistory);
                setStats(nextStats);
              }}
            />
          )}

          {activeSection === 'documents' && (
            <DocumentsView
              documents={documents}
              onDocumentsChange={(nextDocs, nextStats) => {
                setDocuments(nextDocs);
                setStats(nextStats);
              }}
              onHistoryUpdated={(nextHistory, nextStats) => {
                setHistory(nextHistory);
                setStats(nextStats);
              }}
              onAskDocument={handleAskDocument}
              initialInspect={initialInspect}
              onClearInitialInspect={() => setInitialInspect(null)}
              triggerUploadCount={uploadTriggerCount}
            />
          )}

          {activeSection === 'chat' && (
            <ChatView
              documents={documents}
              threads={threads}
              activeThreadId={activeThreadId}
              initialScopeDocIds={initialChatScope}
              onSelectThread={setActiveThreadId}
              onThreadsUpdated={(nextThreads, nextStats, nextHistory) => {
                setThreads(nextThreads);
                if (nextStats) setStats(nextStats);
                if (nextHistory) setHistory(nextHistory);
              }}
              onClearInitialScope={() => setInitialChatScope([])}
            />
          )}

          {activeSection === 'history' && (
            <HistoryView
              history={history}
              onHistoryCleared={(nextHistory, nextStats) => {
                setHistory(nextHistory);
                setStats(nextStats);
              }}
              onOpenThread={(threadId) => {
                setActiveThreadId(threadId);
                setActiveSection('chat');
              }}
              onInspectDocument={(docId) => handleInspectDocument(docId, 'summary')}
            />
          )}

          {activeSection === 'settings' && (
            <SettingsView
              settings={settings}
              onSettingsUpdated={(nextSettings) => setSettings(nextSettings)}
            />
          )}
        </main>
      </div>
    </div>
  );
}
