import type {
  ChatThread,
  Citation,
  CorpusStats,
  DocumentChunk,
  HistoryEntry,
  RAGSettings,
  ResearchDocument,
} from '../types/rag';

export interface BootstrapPayload {
  documents: ResearchDocument[];
  stats: CorpusStats;
  threads: ChatThread[];
  history: HistoryEntry[];
  settings: RAGSettings;
  geminiConfigured: boolean;
}

async function handleResponse<T>(res: Response): Promise<T> {
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.error || `Request failed (${res.status})`);
  }
  return data as T;
}

export async function fetchBootstrap(): Promise<BootstrapPayload> {
  const res = await fetch('/api/bootstrap');
  return handleResponse<BootstrapPayload>(res);
}

export async function uploadDocument(
  file: File,
  metadata?: { title?: string; authors?: string; category?: string; year?: string }
): Promise<{ document: ResearchDocument; stats: CorpusStats }> {
  const form = new FormData();
  form.append('file', file);
  if (metadata?.title) form.append('title', metadata.title);
  if (metadata?.authors) form.append('authors', metadata.authors);
  if (metadata?.category) form.append('category', metadata.category);
  if (metadata?.year) form.append('year', metadata.year);

  const res = await fetch('/api/documents/upload', {
    method: 'POST',
    body: form,
  });
  return handleResponse<{ document: ResearchDocument; stats: CorpusStats }>(res);
}

export async function embedDocument(
  docId: string
): Promise<{ document: ResearchDocument; stats: CorpusStats }> {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/embed`, {
    method: 'POST',
  });
  return handleResponse<{ document: ResearchDocument; stats: CorpusStats }>(res);
}

export async function summarizeDocument(docId: string): Promise<{
  document: ResearchDocument;
  stats: CorpusStats;
  history: HistoryEntry[];
}> {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/summarize`, {
    method: 'POST',
  });
  return handleResponse<{
    document: ResearchDocument;
    stats: CorpusStats;
    history: HistoryEntry[];
  }>(res);
}

export async function fetchDocumentChunks(docId: string): Promise<{ chunks: DocumentChunk[] }> {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}/chunks`);
  return handleResponse<{ chunks: DocumentChunk[] }>(res);
}

export async function deleteDocument(docId: string): Promise<{ ok: boolean; stats: CorpusStats }> {
  const res = await fetch(`/api/documents/${encodeURIComponent(docId)}`, {
    method: 'DELETE',
  });
  return handleResponse<{ ok: boolean; stats: CorpusStats }>(res);
}

export async function searchCorpus(payload: {
  query: string;
  scopeDocIds?: string[];
  mode?: RAGSettings['retrievalMode'];
  topK?: number;
}): Promise<{
  results: Citation[];
  stats: CorpusStats;
  history: HistoryEntry[];
}> {
  const res = await fetch('/api/search', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleResponse<{
    results: Citation[];
    stats: CorpusStats;
    history: HistoryEntry[];
  }>(res);
}

export async function sendChatQuestion(payload: {
  message: string;
  threadId?: string;
  scopeDocIds?: string[];
}): Promise<{
  thread: ChatThread;
  threads: ChatThread[];
  stats: CorpusStats;
  history: HistoryEntry[];
}> {
  const res = await fetch('/api/chat', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  return handleResponse<{
    thread: ChatThread;
    threads: ChatThread[];
    stats: CorpusStats;
    history: HistoryEntry[];
  }>(res);
}

export async function deleteThread(
  threadId: string
): Promise<{ ok: boolean; threads: ChatThread[] }> {
  const res = await fetch(`/api/threads/${encodeURIComponent(threadId)}`, {
    method: 'DELETE',
  });
  return handleResponse<{ ok: boolean; threads: ChatThread[] }>(res);
}

export async function saveSettings(
  patch: Partial<RAGSettings>
): Promise<{ settings: RAGSettings }> {
  const res = await fetch('/api/settings', {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(patch),
  });
  return handleResponse<{ settings: RAGSettings }>(res);
}

export async function clearAllHistory(): Promise<{
  ok: boolean;
  history: HistoryEntry[];
  stats: CorpusStats;
}> {
  const res = await fetch('/api/history', {
    method: 'DELETE',
  });
  return handleResponse<{
    ok: boolean;
    history: HistoryEntry[];
    stats: CorpusStats;
  }>(res);
}
