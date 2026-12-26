export type DocumentFileType = 'PDF' | 'DOCX' | 'TXT' | 'MD' | 'CSV' | 'JSON';

export type DocumentStatus = 'indexed' | 'needs_embedding' | 'processing' | 'error';

export interface DocumentSummary {
  executiveSummary: string;
  keyFindings: string[];
  importantPoints: string[];
  methodology: string;
  generatedAt: string;
}

export interface DocumentChunk {
  id: string;
  docId: string;
  docTitle: string;
  fileName: string;
  page: number;
  section: string;
  chunkIndex: number;
  text: string;
  charCount: number;
  tokenEstimate: number;
  hasEmbedding?: boolean;
}

export interface ResearchDocument {
  id: string;
  title: string;
  authors: string;
  year: string;
  category: string;
  fileName: string;
  fileType: DocumentFileType;
  sizeBytes: number;
  pages: number;
  chunkCount: number;
  status: DocumentStatus;
  uploadedAt: string;
  embeddedChunkCount: number;
  summary: DocumentSummary | null;
  isSample?: boolean;
}

export interface Citation {
  index: number;
  chunkId: string;
  docId: string;
  docTitle: string;
  fileName: string;
  page: number;
  section: string;
  score: number;
  matchType: 'hybrid' | 'semantic' | 'lexical';
  excerpt: string;
}

export interface ChatMessage {
  id: string;
  role: 'user' | 'assistant';
  content: string;
  citations: Citation[];
  createdAt: string;
  model?: string;
  scopeDocIds?: string[];
  followUps?: string[];
  error?: string;
}

export interface ChatThread {
  id: string;
  title: string;
  scopeDocIds: string[];
  messages: ChatMessage[];
  createdAt: string;
  updatedAt: string;
}

export type HistoryEntryType = 'chat' | 'summary' | 'search';

export interface HistoryEntry {
  id: string;
  type: HistoryEntryType;
  title: string;
  preview: string;
  docIds: string[];
  docTitles: string[];
  threadId?: string;
  createdAt: string;
}

export interface RAGSettings {
  chunkSize: number;
  chunkOverlap: number;
  topK: number;
  similarityThreshold: number;
  retrievalMode: 'hybrid' | 'semantic' | 'lexical';
  model: 'gemini-helium' | 'gemini-3.5-flash-lite';
  thinkingLevel: 'low' | 'medium' | 'high';
  citationStrictness: 'strict' | 'balanced';
  summaryLength: 'concise' | 'detailed';
  theme: 'dark' | 'light';
}

export interface CorpusStats {
  documentCount: number;
  totalChunks: number;
  embeddedChunks: number;
  queryCount: number;
  summaryCount: number;
  avgCitations: number;
  totalSizeBytes: number;
}

export interface PythonBackendFile {
  name: string;
  path: string;
  language: string;
  description: string;
  content: string;
}

export type NavSection =
  | 'dashboard'
  | 'documents'
  | 'chat'
  | 'history'
  | 'settings';
