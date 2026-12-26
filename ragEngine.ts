import fs from 'fs';
import path from 'path';
import crypto from 'crypto';
import mammoth from 'mammoth';
import { extractText, getDocumentProxy } from 'unpdf';
import { SEED_PAPERS } from './seedPapers.js';
import { cosineSimilarity } from './geminiClient.js';
import type {
  ChatThread,
  Citation,
  CorpusStats,
  DocumentChunk,
  DocumentFileType,
  HistoryEntry,
  RAGSettings,
  ResearchDocument,
} from '../src/types/rag.js';

interface StoredChunk extends DocumentChunk {
  embedding?: number[];
}

interface StoreData {
  documents: ResearchDocument[];
  chunks: StoredChunk[];
  threads: ChatThread[];
  history: HistoryEntry[];
  settings: RAGSettings;
}

export const DEFAULT_SETTINGS: RAGSettings = {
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

const DATA_DIR = path.resolve(process.cwd(), '.vellum-data');
const STORE_PATH = path.join(DATA_DIR, 'store.json');

const STOP_WORDS = new Set([
  'the', 'and', 'for', 'that', 'with', 'this', 'from', 'are', 'was', 'were',
  'have', 'has', 'had', 'not', 'but', 'you', 'your', 'can', 'will', 'into',
  'about', 'which', 'what', 'when', 'where', 'how', 'why', 'who', 'than',
  'then', 'also', 'their', 'there', 'these', 'those', 'such', 'over', 'more',
  'most', 'some', 'only', 'very', 'just', 'been', 'being', 'does', 'did',
  'its', 'our', 'out', 'per', 'via', 'all', 'any', 'both', 'each', 'few',
]);

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9\-_]+/g, ' ')
    .split(/\s+/)
    .filter((token) => token.length > 1 && !STOP_WORDS.has(token));
}

function estimateTokens(text: string): number {
  return Math.max(1, Math.round(text.length / 4));
}

export function splitIntoChunks(
  docId: string,
  docTitle: string,
  fileName: string,
  sections: Array<{ page: number; heading: string; text: string }>,
  chunkSize = 750,
  chunkOverlap = 120
): StoredChunk[] {
  const safeSize = Math.max(250, Math.min(2000, chunkSize));
  const safeOverlap = Math.max(0, Math.min(Math.floor(safeSize / 2), chunkOverlap));
  const chunks: StoredChunk[] = [];
  let idx = 0;

  for (const section of sections) {
    const clean = section.text.replace(/\r\n/g, '\n').replace(/\s+/g, ' ').trim();
    if (!clean) continue;

    if (clean.length <= safeSize) {
      chunks.push({
        id: `${docId}_chk_${idx}`,
        docId,
        docTitle,
        fileName,
        page: section.page,
        section: section.heading || `Section ${section.page}`,
        chunkIndex: idx,
        text: clean,
        charCount: clean.length,
        tokenEstimate: estimateTokens(clean),
        hasEmbedding: false,
      });
      idx += 1;
      continue;
    }

    let start = 0;
    while (start < clean.length) {
      let end = Math.min(clean.length, start + safeSize);
      if (end < clean.length) {
        const sentenceBreak = clean.lastIndexOf('. ', end);
        if (sentenceBreak > start + safeSize * 0.55) {
          end = sentenceBreak + 1;
        } else {
          const spaceBreak = clean.lastIndexOf(' ', end);
          if (spaceBreak > start + safeSize * 0.6) {
            end = spaceBreak;
          }
        }
      }

      const slice = clean.slice(start, end).trim();
      if (slice.length > 0) {
        chunks.push({
          id: `${docId}_chk_${idx}`,
          docId,
          docTitle,
          fileName,
          page: section.page,
          section: section.heading || `Page ${section.page}`,
          chunkIndex: idx,
          text: slice,
          charCount: slice.length,
          tokenEstimate: estimateTokens(slice),
          hasEmbedding: false,
        });
        idx += 1;
      }

      if (end >= clean.length) break;
      start = Math.max(start + 1, end - safeOverlap);
    }
  }

  return chunks;
}

function buildSeedStore(): StoreData {
  const documents: ResearchDocument[] = [];
  const chunks: StoredChunk[] = [];

  for (const paper of SEED_PAPERS) {
    const paperChunks = splitIntoChunks(
      paper.id,
      paper.title,
      paper.fileName,
      paper.sections,
      DEFAULT_SETTINGS.chunkSize,
      DEFAULT_SETTINGS.chunkOverlap
    );
    const totalChars = paper.sections.reduce((acc, s) => acc + s.text.length, 0);

    documents.push({
      id: paper.id,
      title: paper.title,
      authors: paper.authors,
      year: paper.year,
      category: paper.category,
      fileName: paper.fileName,
      fileType: paper.fileType,
      sizeBytes: Math.max(48_000, totalChars * 42),
      pages: paper.pages,
      chunkCount: paperChunks.length,
      status: 'needs_embedding',
      uploadedAt: paper.summary.generatedAt,
      embeddedChunkCount: 0,
      summary: paper.summary,
      isSample: true,
    });
    chunks.push(...paperChunks);
  }

  const history: HistoryEntry[] = [
    {
      id: 'hist_seed_summary_1',
      type: 'summary',
      title: 'Adaptive Hybrid Retrieval for Long-Context Scientific Synthesis',
      preview:
        'AHR raises Recall@5 by 14.2 percentage points over dense-only baselines and cuts unsupported citations by 31%.',
      docIds: ['doc_hybrid_rag_2025'],
      docTitles: ['Adaptive Hybrid Retrieval for Long-Context Scientific Synthesis'],
      createdAt: '2026-12-20T14:20:00.000Z',
    },
    {
      id: 'hist_seed_summary_2',
      type: 'summary',
      title: 'Solid-State Thermal Buffers for Seasonal Grid Decarbonization',
      preview:
        'Refractory ceramic thermal buffers achieve 91–94% efficiency for industrial steam dispatch at under $22/kWh-th.',
      docIds: ['doc_grid_storage_2026'],
      docTitles: ['Solid-State Thermal Buffers for Seasonal Grid Decarbonization'],
      createdAt: '2026-12-22T09:15:00.000Z',
    },
  ];

  return {
    documents,
    chunks,
    threads: [],
    history,
    settings: { ...DEFAULT_SETTINGS },
  };
}

class RAGStore {
  private data: StoreData;

  constructor() {
    this.data = this.load();
  }

  private load(): StoreData {
    try {
      if (fs.existsSync(STORE_PATH)) {
        const raw = fs.readFileSync(STORE_PATH, 'utf-8');
        const parsed = JSON.parse(raw) as StoreData;
        if (parsed && Array.isArray(parsed.documents) && Array.isArray(parsed.chunks)) {
          return {
            documents: parsed.documents,
            chunks: parsed.chunks,
            threads: parsed.threads ?? [],
            history: parsed.history ?? [],
            settings: { ...DEFAULT_SETTINGS, ...(parsed.settings ?? {}) },
          };
        }
      }
    } catch {
      // Fall back to fresh seed store if local store is corrupted
    }
    const seeded = buildSeedStore();
    this.persist(seeded);
    return seeded;
  }

  private persist(target: StoreData = this.data): void {
    try {
      if (!fs.existsSync(DATA_DIR)) {
        fs.mkdirSync(DATA_DIR, { recursive: true });
      }
      fs.writeFileSync(STORE_PATH, JSON.stringify(target, null, 2), 'utf-8');
    } catch {
      // Non-fatal in read-only sandboxes
    }
  }

  getDocuments(): ResearchDocument[] {
    return this.data.documents;
  }

  getDocumentById(id: string): ResearchDocument | undefined {
    return this.data.documents.find((d) => d.id === id);
  }

  getChunksForDoc(docId: string): StoredChunk[] {
    return this.data.chunks.filter((c) => c.docId === docId);
  }

  getAllChunks(scopeDocIds?: string[]): StoredChunk[] {
    if (!scopeDocIds || scopeDocIds.length === 0) {
      return this.data.chunks;
    }
    const scope = new Set(scopeDocIds);
    return this.data.chunks.filter((c) => scope.has(c.docId));
  }

  publicChunkView(chunk: StoredChunk): DocumentChunk {
    const { embedding: _embedding, ...rest } = chunk;
    return {
      ...rest,
      hasEmbedding: Boolean(chunk.embedding && chunk.embedding.length > 0),
    };
  }

  addDocument(doc: ResearchDocument, newChunks: StoredChunk[]): void {
    this.data.documents.unshift(doc);
    this.data.chunks.push(...newChunks);
    this.persist();
  }

  updateDocumentEmbeddings(docId: string, vectors: number[][]): ResearchDocument | undefined {
    const docChunks = this.data.chunks.filter((c) => c.docId === docId);
    let embeddedCount = 0;
    for (let i = 0; i < docChunks.length; i++) {
      if (vectors[i] && vectors[i].length > 0) {
        docChunks[i].embedding = vectors[i];
        docChunks[i].hasEmbedding = true;
        embeddedCount += 1;
      }
    }
    const doc = this.data.documents.find((d) => d.id === docId);
    if (doc) {
      doc.embeddedChunkCount = embeddedCount;
      doc.status = embeddedCount === doc.chunkCount && doc.chunkCount > 0 ? 'indexed' : 'needs_embedding';
    }
    this.persist();
    return doc;
  }

  updateDocumentSummary(docId: string, summary: ResearchDocument['summary']): ResearchDocument | undefined {
    const doc = this.data.documents.find((d) => d.id === docId);
    if (!doc) return undefined;
    doc.summary = summary;
    if (summary) {
      this.addHistoryEntry({
        id: `hist_${crypto.randomUUID()}`,
        type: 'summary',
        title: doc.title,
        preview: summary.executiveSummary.slice(0, 180),
        docIds: [doc.id],
        docTitles: [doc.title],
        createdAt: summary.generatedAt,
      });
    } else {
      this.persist();
    }
    return doc;
  }

  deleteDocument(docId: string): boolean {
    const before = this.data.documents.length;
    this.data.documents = this.data.documents.filter((d) => d.id !== docId);
    if (this.data.documents.length === before) return false;
    this.data.chunks = this.data.chunks.filter((c) => c.docId !== docId);
    this.persist();
    return true;
  }

  getThreads(): ChatThread[] {
    return this.data.threads;
  }

  getThread(threadId: string): ChatThread | undefined {
    return this.data.threads.find((t) => t.id === threadId);
  }

  upsertThread(thread: ChatThread): void {
    const idx = this.data.threads.findIndex((t) => t.id === thread.id);
    if (idx >= 0) {
      this.data.threads[idx] = thread;
    } else {
      this.data.threads.unshift(thread);
    }
    this.persist();
  }

  deleteThread(threadId: string): boolean {
    const before = this.data.threads.length;
    this.data.threads = this.data.threads.filter((t) => t.id !== threadId);
    if (this.data.threads.length === before) return false;
    this.persist();
    return true;
  }

  getHistory(): HistoryEntry[] {
    return this.data.history;
  }

  addHistoryEntry(entry: HistoryEntry): void {
    this.data.history.unshift(entry);
    if (this.data.history.length > 100) {
      this.data.history = this.data.history.slice(0, 100);
    }
    this.persist();
  }

  clearHistory(): void {
    this.data.history = [];
    this.persist();
  }

  getSettings(): RAGSettings {
    return this.data.settings;
  }

  updateSettings(patch: Partial<RAGSettings>): RAGSettings {
    this.data.settings = { ...this.data.settings, ...patch };
    this.persist();
    return this.data.settings;
  }

  getStats(): CorpusStats {
    const totalChunks = this.data.chunks.length;
    const embeddedChunks = this.data.chunks.filter(
      (c) => Boolean(c.embedding && c.embedding.length > 0)
    ).length;
    const assistantMessages = this.data.threads.flatMap((t) =>
      t.messages.filter((m) => m.role === 'assistant')
    );
    const totalCitations = assistantMessages.reduce(
      (acc, m) => acc + (m.citations?.length ?? 0),
      0
    );
    const totalSizeBytes = this.data.documents.reduce((acc, d) => acc + d.sizeBytes, 0);
    const summaryCount = this.data.documents.filter((d) => Boolean(d.summary)).length;

    return {
      documentCount: this.data.documents.length,
      totalChunks,
      embeddedChunks,
      queryCount: this.data.history.filter((h) => h.type === 'chat' || h.type === 'search').length,
      summaryCount,
      avgCitations:
        assistantMessages.length > 0
          ? Math.round((totalCitations / assistantMessages.length) * 10) / 10
          : 0,
      totalSizeBytes,
    };
  }
}

export const ragStore = new RAGStore();

export async function extractDocumentSections(
  fileName: string,
  buffer: Buffer
): Promise<{
  fileType: DocumentFileType;
  pages: number;
  sections: Array<{ page: number; heading: string; text: string }>;
}> {
  const ext = path.extname(fileName).toLowerCase();

  if (ext === '.pdf') {
    const uint8 = new Uint8Array(buffer);
    const pdf = await getDocumentProxy(uint8);
    const result = await extractText(pdf, { mergePages: false });
    const pageTexts = Array.isArray(result.text) ? result.text : [String(result.text ?? '')];
    const sections = pageTexts
      .map((pageText, index) => ({
        page: index + 1,
        heading: `Page ${index + 1}`,
        text: pageText.trim(),
      }))
      .filter((s) => s.text.length > 0);
    return {
      fileType: 'PDF',
      pages: Math.max(1, pageTexts.length),
      sections: sections.length > 0 ? sections : [{ page: 1, heading: 'Document Text', text: '' }],
    };
  }

  if (ext === '.docx') {
    const result = await mammoth.extractRawText({ buffer });
    const text = result.value ?? '';
    const paragraphs = text.split(/\n{2,}/).filter((p) => p.trim().length > 0);
    const sections = paragraphs.map((p, i) => ({
      page: Math.floor(i / 4) + 1,
      heading: `Section ${i + 1}`,
      text: p.trim(),
    }));
    return {
      fileType: 'DOCX',
      pages: Math.max(1, Math.ceil(paragraphs.length / 4)),
      sections,
    };
  }

  const rawText = buffer.toString('utf-8').replace(/\r\n/g, '\n');

  if (ext === '.md' || ext === '.markdown') {
    const lines = rawText.split('\n');
    const sections: Array<{ page: number; heading: string; text: string }> = [];
    let currentHeading = 'Overview';
    let currentLines: string[] = [];
    let sectionNum = 1;

    for (const line of lines) {
      const headingMatch = line.match(/^#{1,3}\s+(.+)/);
      if (headingMatch) {
        if (currentLines.join('\n').trim().length > 0) {
          sections.push({
            page: Math.max(1, Math.ceil(sectionNum / 2)),
            heading: currentHeading,
            text: currentLines.join('\n').trim(),
          });
          sectionNum += 1;
        }
        currentHeading = headingMatch[1].trim();
        currentLines = [];
      } else {
        currentLines.push(line);
      }
    }
    if (currentLines.join('\n').trim().length > 0) {
      sections.push({
        page: Math.max(1, Math.ceil(sectionNum / 2)),
        heading: currentHeading,
        text: currentLines.join('\n').trim(),
      });
    }
    return {
      fileType: 'MD',
      pages: Math.max(1, Math.ceil(sections.length / 2)),
      sections: sections.length > 0 ? sections : [{ page: 1, heading: 'Document', text: rawText }],
    };
  }

  if (ext === '.csv') {
    const lines = rawText.split('\n').filter((l) => l.trim().length > 0);
    const header = lines[0] ?? '';
    const sections: Array<{ page: number; heading: string; text: string }> = [];
    const rowsPerPage = 25;
    for (let i = 1; i < lines.length; i += rowsPerPage) {
      const chunkRows = lines.slice(i, i + rowsPerPage);
      sections.push({
        page: Math.floor(i / rowsPerPage) + 1,
        heading: `Rows ${i}–${i + chunkRows.length - 1}`,
        text: [header, ...chunkRows].join('\n'),
      });
    }
    return {
      fileType: 'CSV',
      pages: Math.max(1, sections.length),
      sections: sections.length > 0 ? sections : [{ page: 1, heading: 'CSV Table', text: rawText }],
    };
  }

  if (ext === '.json') {
    let pretty = rawText;
    try {
      pretty = JSON.stringify(JSON.parse(rawText), null, 2);
    } catch {
      pretty = rawText;
    }
    return {
      fileType: 'JSON',
      pages: Math.max(1, Math.ceil(pretty.length / 2400)),
      sections: [{ page: 1, heading: 'JSON Payload', text: pretty }],
    };
  }

  const blocks = rawText.split(/\n{2,}/).filter((b) => b.trim().length > 0);
  const sections = blocks.map((block, i) => ({
    page: Math.floor(i / 4) + 1,
    heading: `Section ${i + 1}`,
    text: block.trim(),
  }));
  return {
    fileType: 'TXT',
    pages: Math.max(1, Math.ceil(blocks.length / 4)),
    sections: sections.length > 0 ? sections : [{ page: 1, heading: 'Document', text: rawText }],
  };
}

/**
 * Retrieve relevant chunks via BM25 lexical scoring, dense vector cosine similarity,
 * or weighted Reciprocal Rank Fusion (RRF).
 */
export function retrieveChunks(
  query: string,
  options: {
    scopeDocIds?: string[];
    topK?: number;
    threshold?: number;
    mode?: 'hybrid' | 'semantic' | 'lexical';
    queryEmbedding?: number[];
  }
): Citation[] {
  const candidates = ragStore.getAllChunks(options.scopeDocIds);
  if (candidates.length === 0) return [];

  const mode = options.mode ?? 'hybrid';
  const topK = Math.max(1, Math.min(12, options.topK ?? 5));
  const threshold = options.threshold ?? 0.0;
  const queryTokens = tokenize(query);

  // BM25 parameters
  const N = candidates.length;
  const avgdl = Math.max(
    1,
    candidates.reduce((acc, c) => acc + tokenize(c.text).length, 0) / Math.max(1, N)
  );
  const docFreq = new Map<string, number>();
  const chunkTokensList = candidates.map((c) => {
    const tokens = tokenize(`${c.section} ${c.text}`);
    const unique = new Set(tokens);
    for (const token of unique) {
      docFreq.set(token, (docFreq.get(token) ?? 0) + 1);
    }
    return tokens;
  });

  const k1 = 1.5;
  const b = 0.75;

  const lexicalScores = candidates.map((_, idx) => {
    const tokens = chunkTokensList[idx];
    const dl = tokens.length || 1;
    const tf = new Map<string, number>();
    for (const t of tokens) tf.set(t, (tf.get(t) ?? 0) + 1);

    let score = 0;
    for (const qt of queryTokens) {
      const f = tf.get(qt) ?? 0;
      if (f === 0) continue;
      const df = docFreq.get(qt) ?? 0;
      const idf = Math.log(1 + (N - df + 0.5) / (df + 0.5));
      const num = f * (k1 + 1);
      const denom = f + k1 * (1 - b + b * (dl / avgdl));
      score += idf * (num / denom);
    }
    return score;
  });

  const hasSemantic = Boolean(
    options.queryEmbedding &&
      options.queryEmbedding.length > 0 &&
      candidates.some((c) => c.embedding && c.embedding.length > 0)
  );

  const semanticScores = candidates.map((c) =>
    hasSemantic && options.queryEmbedding && c.embedding
      ? Math.max(0, cosineSimilarity(options.queryEmbedding, c.embedding))
      : 0
  );

  const maxLex = Math.max(0.0001, ...lexicalScores);

  const lexicalRankOrder = candidates
    .map((_, i) => i)
    .sort((a, bIdx) => lexicalScores[bIdx] - lexicalScores[a]);
  const semanticRankOrder = candidates
    .map((_, i) => i)
    .sort((a, bIdx) => semanticScores[bIdx] - semanticScores[a]);

  const lexRank = new Map<number, number>();
  lexicalRankOrder.forEach((origIdx, r) => lexRank.set(origIdx, r + 1));
  const semRank = new Map<number, number>();
  semanticRankOrder.forEach((origIdx, r) => semRank.set(origIdx, r + 1));

  const rrfK = 60;
  const maxRrf = 1 / (rrfK + 1);

  const scored = candidates.map((chunk, i) => {
    let score = 0;
    let matchType: Citation['matchType'] = 'lexical';

    if (mode === 'semantic' && hasSemantic) {
      score = semanticScores[i];
      matchType = 'semantic';
    } else if (mode === 'hybrid' && hasSemantic) {
      const rrf =
        0.58 * (1 / (rrfK + (semRank.get(i) ?? N))) +
        0.42 * (1 / (rrfK + (lexRank.get(i) ?? N)));
      score = Math.min(0.99, (rrf / maxRrf) * 0.92 + (lexicalScores[i] / maxLex) * 0.08);
      matchType = 'hybrid';
    } else {
      score = lexicalScores[i] > 0 ? Math.min(0.98, lexicalScores[i] / maxLex) : 0;
      matchType = 'lexical';
    }

    return { chunk, score: Math.round(score * 100) / 100, matchType };
  });

  return scored
    .filter((item) => item.score >= threshold && item.score > 0)
    .sort((a, bItem) => bItem.score - a.score)
    .slice(0, topK)
    .map((item, idx) => ({
      index: idx + 1,
      chunkId: item.chunk.id,
      docId: item.chunk.docId,
      docTitle: item.chunk.docTitle,
      fileName: item.chunk.fileName,
      page: item.chunk.page,
      section: item.chunk.section,
      score: item.score,
      matchType: item.matchType,
      excerpt:
        item.chunk.text.length > 340
          ? `${item.chunk.text.slice(0, 340).trim()}…`
          : item.chunk.text,
    }));
}
