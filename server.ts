import 'dotenv/config';
import express from 'express';
import crypto from 'crypto';
import path from 'path';
import multer from 'multer';
import { createServer as createViteServer } from 'vite';
import {
  ai,
  embedTexts,
  formatGeminiError,
  isGeminiConfigured,
} from './server/geminiClient.js';
import {
  extractDocumentSections,
  ragStore,
  retrieveChunks,
  splitIntoChunks,
} from './server/ragEngine.js';
import type { ChatMessage, ChatThread, DocumentSummary, RAGSettings } from './src/types/rag.js';

const PORT = 3000;
const app = express();
app.use(express.json({ limit: '10mb' }));

const upload = multer({
  storage: multer.memoryStorage(),
  limits: { fileSize: 20 * 1024 * 1024 },
});

const ALLOWED_EXTENSIONS = new Set([
  '.pdf',
  '.docx',
  '.txt',
  '.md',
  '.markdown',
  '.csv',
  '.json',
]);

function parseModelJson<T>(rawText: string): T | null {
  const cleaned = rawText
    .trim()
    .replace(/^```(?:json)?\s*/i, '')
    .replace(/\s*```$/, '')
    .trim();
  try {
    return JSON.parse(cleaned) as T;
  } catch {
    return null;
  }
}

function clampNumber(value: unknown, min: number, max: number, fallback: number): number {
  const num = Number(value);
  if (!Number.isFinite(num)) return fallback;
  return Math.max(min, Math.min(max, num));
}

app.get('/api/bootstrap', (_req, res) => {
  res.json({
    documents: ragStore.getDocuments(),
    stats: ragStore.getStats(),
    threads: ragStore.getThreads(),
    history: ragStore.getHistory(),
    settings: ragStore.getSettings(),
    geminiConfigured: isGeminiConfigured(),
  });
});

app.post('/api/documents/upload', upload.single('file'), async (req, res) => {
  try {
    const file = req.file;
    if (!file) {
      res.status(400).json({ error: 'No file provided. Select a PDF, DOCX, TXT, MD, CSV, or JSON file.' });
      return;
    }

    const ext = path.extname(file.originalname).toLowerCase();
    if (!ALLOWED_EXTENSIONS.has(ext)) {
      res.status(400).json({
        error: `Unsupported file type "${ext || 'unknown'}". Upload a PDF, DOCX, TXT, MD, CSV, or JSON file.`,
      });
      return;
    }

    const { fileType, pages, sections } = await extractDocumentSections(
      file.originalname,
      file.buffer
    );
    const settings = ragStore.getSettings();
    const docId = `doc_${crypto.randomUUID().slice(0, 10)}`;
    const baseName = path.basename(file.originalname, path.extname(file.originalname));
    const title = String(req.body.title || baseName).replace(/[_-]+/g, ' ').trim();
    const authors = String(req.body.authors || 'Uploaded Source').trim();
    const category = String(req.body.category || 'Uploaded Papers').trim();
    const year = String(req.body.year || new Date().getFullYear()).trim();

    const chunks = splitIntoChunks(
      docId,
      title,
      file.originalname,
      sections,
      settings.chunkSize,
      settings.chunkOverlap
    );

    if (chunks.length === 0) {
      res.status(422).json({ error: 'No readable text could be extracted from this file.' });
      return;
    }

    const doc = {
      id: docId,
      title,
      authors,
      year,
      category,
      fileName: file.originalname,
      fileType,
      sizeBytes: file.size,
      pages,
      chunkCount: chunks.length,
      status: 'needs_embedding' as const,
      uploadedAt: new Date().toISOString(),
      embeddedChunkCount: 0,
      summary: null,
      isSample: false,
    };

    ragStore.addDocument(doc, chunks);

    // Attempt semantic embedding when configured; keep lexical indexing ready if offline
    if (isGeminiConfigured()) {
      try {
        const vectors = await embedTexts(chunks.map((c) => c.text));
        ragStore.updateDocumentEmbeddings(docId, vectors);
      } catch {
        // Leave status as needs_embedding so user can retry explicitly
      }
    }

    const updatedDoc = ragStore.getDocumentById(docId) ?? doc;
    res.status(201).json({
      document: updatedDoc,
      stats: ragStore.getStats(),
    });
  } catch (err) {
    const formatted = formatGeminiError(err);
    res.status(formatted.status).json({ error: formatted.message });
  }
});

app.post('/api/documents/:id/embed', async (req, res) => {
  try {
    const docId = String(req.params.id);
    const doc = ragStore.getDocumentById(docId);
    if (!doc) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }
    const chunks = ragStore.getChunksForDoc(docId);
    if (chunks.length === 0) {
      res.status(422).json({ error: 'Document contains no text chunks to embed.' });
      return;
    }
    const vectors = await embedTexts(chunks.map((c) => c.text));
    const updated = ragStore.updateDocumentEmbeddings(docId, vectors);
    res.json({
      document: updated,
      stats: ragStore.getStats(),
    });
  } catch (err) {
    const formatted = formatGeminiError(err);
    res.status(formatted.status).json({ error: formatted.message });
  }
});

app.post('/api/documents/:id/summarize', async (req, res) => {
  try {
    const docId = String(req.params.id);
    const doc = ragStore.getDocumentById(docId);
    if (!doc) {
      res.status(404).json({ error: 'Document not found.' });
      return;
    }
    if (!isGeminiConfigured()) {
      res.status(503).json({
        error: 'GEMINI_API_KEY is not configured. Check Settings > Secrets to generate AI summaries.',
      });
      return;
    }

    const settings = ragStore.getSettings();
    const chunks = ragStore.getChunksForDoc(docId);
    const combinedText = chunks
      .slice(0, 18)
      .map((c) => `[${c.section}, p.${c.page}] ${c.text}`)
      .join('\n\n');

    const lengthGuidance =
      settings.summaryLength === 'detailed'
        ? 'Write a thorough executive summary (4-5 sentences), 4-6 keyFindings, and 3-5 importantPoints.'
        : 'Write a crisp executive summary (2-3 sentences), 3-4 keyFindings, and 2-3 importantPoints.';

    const interaction = await ai.interactions.create({
      model: settings.model,
      input: `Synthesize the following research document titled "${doc.title}" by ${doc.authors}.\n\n${combinedText}`,
      system_instruction: `You are a careful scientific research editor. Only state facts grounded in the provided document text. ${lengthGuidance}`,
      generation_config: {
        thinking_level: settings.model === 'gemini-3.5-flash-lite' ? 'minimal' : settings.thinkingLevel,
      },
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: {
            executiveSummary: { type: 'string' },
            keyFindings: { type: 'array', items: { type: 'string' } },
            importantPoints: { type: 'array', items: { type: 'string' } },
            methodology: { type: 'string' },
          },
          required: ['executiveSummary', 'keyFindings', 'importantPoints', 'methodology'],
        },
      },
      store: false,
    });

    const rawText = interaction.output_text?.trim();
    if (!rawText) {
      res.status(502).json({ error: 'Received an empty summary from the model.' });
      return;
    }

    const parsed = parseModelJson<Omit<DocumentSummary, 'generatedAt'>>(rawText);
    if (!parsed || typeof parsed.executiveSummary !== 'string') {
      res.status(502).json({ error: 'Received an invalid summary payload from the model.' });
      return;
    }
    const summary: DocumentSummary = {
      executiveSummary: parsed.executiveSummary,
      keyFindings: parsed.keyFindings ?? [],
      importantPoints: parsed.importantPoints ?? [],
      methodology: parsed.methodology ?? '',
      generatedAt: new Date().toISOString(),
    };

    const updatedDoc = ragStore.updateDocumentSummary(docId, summary);
    res.json({
      document: updatedDoc,
      stats: ragStore.getStats(),
      history: ragStore.getHistory(),
    });
  } catch (err) {
    const formatted = formatGeminiError(err);
    res.status(formatted.status).json({ error: formatted.message });
  }
});

app.get('/api/documents/:id/chunks', (req, res) => {
  const docId = String(req.params.id);
  const doc = ragStore.getDocumentById(docId);
  if (!doc) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  const chunks = ragStore.getChunksForDoc(docId).map((c) => ragStore.publicChunkView(c));
  res.json({ chunks });
});

app.delete('/api/documents/:id', (req, res) => {
  const docId = String(req.params.id);
  const deleted = ragStore.deleteDocument(docId);
  if (!deleted) {
    res.status(404).json({ error: 'Document not found.' });
    return;
  }
  res.json({
    ok: true,
    stats: ragStore.getStats(),
  });
});

app.post('/api/search', async (req, res) => {
  try {
    const query = String(req.body.query ?? '').trim();
    if (!query) {
      res.status(400).json({ error: 'Enter a search query.' });
      return;
    }
    const settings = ragStore.getSettings();
    const scopeDocIds = Array.isArray(req.body.scopeDocIds)
      ? req.body.scopeDocIds.map(String)
      : undefined;
    const allowedModes = new Set(['hybrid', 'semantic', 'lexical']);
    const mode = allowedModes.has(req.body.mode) ? req.body.mode : settings.retrievalMode;
    const topK = Math.round(clampNumber(req.body.topK, 1, 12, settings.topK));

    let queryEmbedding: number[] | undefined;
    if (mode !== 'lexical' && isGeminiConfigured()) {
      const hasAnyEmbeddings = ragStore
        .getAllChunks(scopeDocIds)
        .some((c) => Boolean(c.embedding && c.embedding.length > 0));
      if (hasAnyEmbeddings) {
        try {
          const [vec] = await embedTexts([query]);
          queryEmbedding = vec;
        } catch {
          queryEmbedding = undefined;
        }
      }
    }

    const results = retrieveChunks(query, {
      scopeDocIds,
      topK,
      threshold: Math.min(0.15, settings.similarityThreshold),
      mode,
      queryEmbedding,
    });

    ragStore.addHistoryEntry({
      id: `hist_${crypto.randomUUID()}`,
      type: 'search',
      title: query,
      preview:
        results.length > 0
          ? `Matched ${results.length} passage${results.length === 1 ? '' : 's'} · Top hit: ${results[0].docTitle}`
          : 'No matching passages found above threshold.',
      docIds: Array.from(new Set(results.map((r) => r.docId))),
      docTitles: Array.from(new Set(results.map((r) => r.docTitle))),
      createdAt: new Date().toISOString(),
    });

    res.json({
      results,
      stats: ragStore.getStats(),
      history: ragStore.getHistory(),
    });
  } catch (err) {
    const formatted = formatGeminiError(err);
    res.status(formatted.status).json({ error: formatted.message });
  }
});

app.post('/api/chat', async (req, res) => {
  try {
    const question = String(req.body.message ?? '').trim();
    if (!question) {
      res.status(400).json({ error: 'Enter a research question.' });
      return;
    }
    if (!isGeminiConfigured()) {
      res.status(503).json({
        error: 'GEMINI_API_KEY is not configured. Check Settings > Secrets to run cited RAG chat.',
      });
      return;
    }

    const settings = ragStore.getSettings();
    const scopeDocIds: string[] = Array.isArray(req.body.scopeDocIds)
      ? req.body.scopeDocIds.map(String)
      : [];
    const requestedThreadId = req.body.threadId ? String(req.body.threadId) : undefined;

    let queryEmbedding: number[] | undefined;
    if (settings.retrievalMode !== 'lexical') {
      const hasAnyEmbeddings = ragStore
        .getAllChunks(scopeDocIds)
        .some((c) => Boolean(c.embedding && c.embedding.length > 0));
      if (hasAnyEmbeddings) {
        try {
          const [vec] = await embedTexts([question]);
          queryEmbedding = vec;
        } catch {
          queryEmbedding = undefined;
        }
      }
    }

    const citations = retrieveChunks(question, {
      scopeDocIds,
      topK: settings.topK,
      threshold: 0.05,
      mode: settings.retrievalMode,
      queryEmbedding,
    });

    const contextBlock =
      citations.length > 0
        ? citations
            .map(
              (c) =>
                `[${c.index}] Source: "${c.docTitle}" (${c.fileName}, p.${c.page}, ${c.section})\nExcerpt: ${c.excerpt}`
            )
            .join('\n\n')
        : 'No matching passages were retrieved from the selected documents.';

    const existingThread = requestedThreadId
      ? ragStore.getThread(requestedThreadId)
      : undefined;

    const priorConversation = existingThread
      ? existingThread.messages
          .slice(-6)
          .map((m) => `${m.role === 'user' ? 'Researcher' : 'Vellum'}: ${m.content}`)
          .join('\n\n')
      : '';

    const strictRule =
      settings.citationStrictness === 'strict'
        ? 'Strictly answer using ONLY the retrieved source passages below. If the passages do not contain the answer, explicitly say so without guessing.'
        : 'Prefer facts from the retrieved passages below and clearly distinguish any general background context from cited findings.';

    const systemInstruction = `You are Vellum, a concise research synthesis assistant. ${strictRule} Cite claims inline with bracketed numbers like [1] or [2] matching the numbered passages. Return JSON with fields "answer" (well-structured prose with inline [n] citations) and "followUps" (array of 2-3 short follow-up research questions).`;

    const prompt = [
      priorConversation ? `Previous context:\n${priorConversation}\n` : '',
      `Retrieved Passages:\n${contextBlock}\n`,
      `Research Question:\n${question}`,
    ]
      .filter(Boolean)
      .join('\n');

    const interaction = await ai.interactions.create({
      model: settings.model,
      input: prompt,
      system_instruction: systemInstruction,
      generation_config: {
        thinking_level: settings.model === 'gemini-3.5-flash-lite' ? 'minimal' : settings.thinkingLevel,
      },
      response_format: {
        type: 'text',
        mime_type: 'application/json',
        schema: {
          type: 'object',
          properties: {
            answer: { type: 'string' },
            followUps: { type: 'array', items: { type: 'string' } },
          },
          required: ['answer', 'followUps'],
        },
      },
      store: false,
    });

    const rawText = interaction.output_text?.trim();
    if (!rawText) {
      res.status(502).json({ error: 'Received an empty answer from the model.' });
      return;
    }

    const parsed = parseModelJson<{ answer: string; followUps: string[] }>(rawText);
    if (!parsed || typeof parsed.answer !== 'string') {
      res.status(502).json({ error: 'Received an invalid response payload from the model.' });
      return;
    }
    const now = new Date().toISOString();

    const userMessage: ChatMessage = {
      id: `msg_${crypto.randomUUID()}`,
      role: 'user',
      content: question,
      citations: [],
      createdAt: now,
      scopeDocIds,
    };

    const assistantMessage: ChatMessage = {
      id: `msg_${crypto.randomUUID()}`,
      role: 'assistant',
      content: parsed.answer,
      citations,
      createdAt: new Date().toISOString(),
      model: settings.model,
      scopeDocIds,
      followUps: Array.isArray(parsed.followUps) ? parsed.followUps.slice(0, 3) : [],
    };

    const threadId = existingThread?.id ?? `thr_${crypto.randomUUID().slice(0, 10)}`;
    const thread: ChatThread = existingThread
      ? {
          ...existingThread,
          scopeDocIds,
          messages: [...existingThread.messages, userMessage, assistantMessage],
          updatedAt: assistantMessage.createdAt,
        }
      : {
          id: threadId,
          title: question.length > 56 ? `${question.slice(0, 56).trim()}…` : question,
          scopeDocIds,
          messages: [userMessage, assistantMessage],
          createdAt: now,
          updatedAt: assistantMessage.createdAt,
        };

    ragStore.upsertThread(thread);

    const uniqueDocIds = Array.from(new Set(citations.map((c) => c.docId)));
    const uniqueDocTitles = Array.from(new Set(citations.map((c) => c.docTitle)));
    ragStore.addHistoryEntry({
      id: `hist_${crypto.randomUUID()}`,
      type: 'chat',
      title: question,
      preview: parsed.answer.slice(0, 180),
      docIds: uniqueDocIds,
      docTitles: uniqueDocTitles,
      threadId: thread.id,
      createdAt: assistantMessage.createdAt,
    });

    res.json({
      thread,
      stats: ragStore.getStats(),
      history: ragStore.getHistory(),
      threads: ragStore.getThreads(),
    });
  } catch (err) {
    const formatted = formatGeminiError(err);
    res.status(formatted.status).json({ error: formatted.message });
  }
});

app.delete('/api/threads/:id', (req, res) => {
  const deleted = ragStore.deleteThread(String(req.params.id));
  if (!deleted) {
    res.status(404).json({ error: 'Thread not found.' });
    return;
  }
  res.json({ ok: true, threads: ragStore.getThreads() });
});

app.post('/api/settings', (req, res) => {
  const body = (req.body && typeof req.body === 'object' ? req.body : {}) as Partial<RAGSettings>;
  const current = ragStore.getSettings();
  const patch: Partial<RAGSettings> = {};

  if (body.chunkSize !== undefined) {
    patch.chunkSize = Math.round(clampNumber(body.chunkSize, 300, 1800, current.chunkSize));
  }
  if (body.chunkOverlap !== undefined) {
    const nextSize = patch.chunkSize ?? current.chunkSize;
    patch.chunkOverlap = Math.round(
      clampNumber(body.chunkOverlap, 0, Math.min(400, Math.floor(nextSize / 2)), current.chunkOverlap)
    );
  }
  if (body.topK !== undefined) {
    patch.topK = Math.round(clampNumber(body.topK, 1, 12, current.topK));
  }
  if (body.similarityThreshold !== undefined) {
    patch.similarityThreshold = clampNumber(body.similarityThreshold, 0, 1, current.similarityThreshold);
  }
  if (body.retrievalMode === 'hybrid' || body.retrievalMode === 'semantic' || body.retrievalMode === 'lexical') {
    patch.retrievalMode = body.retrievalMode;
  }
  if (body.model === 'gemini-helium' || body.model === 'gemini-3.5-flash-lite') {
    patch.model = body.model;
  }
  if (body.thinkingLevel === 'low' || body.thinkingLevel === 'medium' || body.thinkingLevel === 'high') {
    patch.thinkingLevel = body.thinkingLevel;
  }
  if (body.citationStrictness === 'strict' || body.citationStrictness === 'balanced') {
    patch.citationStrictness = body.citationStrictness;
  }
  if (body.summaryLength === 'concise' || body.summaryLength === 'detailed') {
    patch.summaryLength = body.summaryLength;
  }
  if (body.theme === 'dark' || body.theme === 'light') {
    patch.theme = body.theme;
  }

  const settings = ragStore.updateSettings(patch);
  res.json({ settings });
});

app.delete('/api/history', (_req, res) => {
  ragStore.clearHistory();
  res.json({ ok: true, history: [], stats: ragStore.getStats() });
});

async function startServer() {
  if (process.env.NODE_ENV === 'production') {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  } else {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`Vellum server running on http://localhost:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start Vellum server:', err);
  process.exit(1);
});
