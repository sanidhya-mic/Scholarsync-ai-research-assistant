import type { DocumentSummary } from '../src/types/rag.js';

export interface SeedPaper {
  id: string;
  title: string;
  authors: string;
  year: string;
  category: string;
  fileName: string;
  fileType: 'PDF' | 'MD';
  pages: number;
  sections: Array<{ page: number; heading: string; text: string }>;
  summary: DocumentSummary;
}

export const SEED_PAPERS: SeedPaper[] = [
  {
    id: 'doc_hybrid_rag_2025',
    title: 'Adaptive Hybrid Retrieval for Long-Context Scientific Synthesis',
    authors: 'M. Lindholm, R. Subramanian, C. Alvarez',
    year: '2025',
    category: 'Information Retrieval',
    fileName: 'Adaptive_Hybrid_Retrieval_2025.pdf',
    fileType: 'PDF',
    pages: 14,
    sections: [
      {
        page: 1,
        heading: '1. Abstract & Problem Framing',
        text: 'Dense vector retrieval excels at capturing paraphrased conceptual relationships in scientific corpora, yet frequently underperforms on exact technical nomenclature, reagent codes, gene symbols, and theorem identifiers. In this study, we introduce Adaptive Hybrid Retrieval (AHR), a dynamic fusion pipeline combining dense bi-encoder embeddings with BM25 lexical scoring and lightweight cross-encoder reranking. Across four peer-reviewed scientific benchmarks (SciFact, BioASQ, PubMedQA, and an internal materials-science corpus of 18,400 papers), AHR improves Recall@5 by 14.2 percentage points over dense-only retrieval and lowers unsupported citation rates by 31%.',
      },
      {
        page: 3,
        heading: '2. Chunking Strategy & Boundary Preservation',
        text: 'Naive fixed-token window splitting routinely bisects empirical tables, mathematical proofs, and experimental methodology blocks. Our experiments compare fixed 512-token chunks against structure-aware recursive splitting that respects Markdown headings, paragraph boundaries, and caption markers with a 15% overlap buffer. Structure-aware chunking at 650–800 characters with 120-character overlap preserves complete experimental claims inside a single retrieval unit, yielding a 9.4% gain in answer faithfulness scored by domain annotators.',
      },
      {
        page: 6,
        heading: '3. Reciprocal Rank Fusion & Weight Calibration',
        text: 'Rather than averaging raw cosine similarity with unbounded BM25 scores, AHR combines ranked lists via weighted Reciprocal Rank Fusion (RRF) with smoothing constant k = 60. Queries containing high IDF technical acronyms, chemical formulas, or numeric thresholds automatically shift fusion weight toward lexical ranking (alpha = 0.42 dense / 0.58 sparse), while open-ended conceptual or comparative queries shift toward dense semantic similarity (alpha = 0.72 dense / 0.28 sparse).',
      },
      {
        page: 9,
        heading: '4. Citation Grounding & Hallucination Mitigation',
        text: 'To audit factual fidelity, we enforce explicit bracketed claim-to-passage attribution during generation. Post-hoc natural language inference verification confirms that constraining the generator to cite numbered source passages reduces hallucinated numeric values from 8.7% to 1.9% on multi-document literature reviews. Crucially, providing exact section titles and page numbers alongside excerpt snippets reduces human verification time per synthesized claim by 47%.',
      },
      {
        page: 12,
        heading: '5. Limitations & Deployment Trade-offs',
        text: 'Hybrid pipelines add roughly 38–65 ms of retrieval overhead per query compared to a single FAISS inner-product lookup, driven primarily by lexical index inversion and optional reranking. On corpora exceeding 250,000 chunks, approximate HNSW graphs with scalar int8 quantization retain 98.4% of exact cosine recall while cutting memory footprint by 3.6×. Future work explores multimodal figure-table embeddings to index plotted results alongside body prose.',
      },
    ],
    summary: {
      executiveSummary:
        'This paper presents Adaptive Hybrid Retrieval (AHR), combining dense semantic embeddings with BM25 lexical scoring via query-aware Reciprocal Rank Fusion. Across four scientific benchmarks, AHR raises Recall@5 by 14.2 percentage points over dense-only baselines and cuts unsupported citations by 31%, while structure-aware chunking substantially improves answer faithfulness.',
      keyFindings: [
        'Query-adaptive fusion shifts weight toward BM25 for exact technical symbols and toward dense vectors for conceptual comparisons.',
        'Structure-aware chunking (650–800 characters, 120-character overlap) improves answer faithfulness by 9.4% compared to naive fixed-token cuts.',
        'Enforced inline passage citations lower hallucinated numeric claims from 8.7% to 1.9% across multi-document reviews.',
        'Scalar int8 quantized HNSW indexes retain 98.4% of exact cosine recall at 3.6× lower memory usage above 250k chunks.',
      ],
      importantPoints: [
        'RRF smoothing constant k = 60 avoids raw scale mismatch between cosine similarity and BM25.',
        'Attaching exact page numbers and section headings cuts human fact-checking time by 47%.',
        'Hybrid lookup introduces modest latency (38–65 ms) relative to dense-only FAISS search.',
      ],
      methodology:
        'Controlled retrieval and faithfulness evaluation across SciFact, BioASQ, PubMedQA, and an 18,400-paper materials-science corpus, combining human expert annotation with NLI-based claim attribution auditing.',
      generatedAt: '2026-12-20T14:20:00.000Z',
    },
  },
  {
    id: 'doc_grid_storage_2026',
    title: 'Solid-State Thermal Buffers for Seasonal Grid Decarbonization',
    authors: 'T. Okafor, E. Lindgren, H. Watanabe',
    year: '2026',
    category: 'Energy Systems',
    fileName: 'Solid_State_Thermal_Buffers_2026.pdf',
    fileType: 'PDF',
    pages: 19,
    sections: [
      {
        page: 1,
        heading: '1. Executive Context',
        text: 'As variable wind and solar penetration surpasses 65% of annual electricity generation in temperate grids, multi-week lulls in winter output expose the economic limits of lithium-ion batteries alone. Solid-state thermal energy storage (TES) units using abundant refractory ceramic bricks or graphitic media store curtailed renewable electricity at 900–1,400 °C, dispatching heat directly to industrial steam networks or cogeneration turbines at capital costs below $22 per kWh-thermal.',
      },
      {
        page: 4,
        heading: '2. Round-Trip Efficiency & Insulation Architecture',
        text: 'Pilot installations operating at 1,150 °C demonstrate daily thermal standby losses under 0.9% through multi-layer microporous silica and radiant foil insulation. Electric-to-heat-to-industrial-steam round-trip efficiency reaches 91–94%, significantly outperforming green hydrogen boilers (58–66%). When reconverted to electricity via supercritical CO2 Brayton cycles, electric-to-electric efficiency averages 42–46%, positioning thermal buffers primarily as industrial decarbonization and peak-shifting assets rather than short-cycle frequency regulators.',
      },
      {
        page: 10,
        heading: '3. Levelized Cost Analysis Across Three Grid Regions',
        text: 'Using hourly dispatch simulations for northern Germany, Texas (ERCOT), and Hokkaido from 2020–2025 weather histories, pairing 10-hour lithium-ion storage with 120-hour ceramic thermal buffers reduces total system balancing costs by 28–37% relative to lithium-ion expansion alone. Payback periods shrink to 4.1 years in industrial corridors facing volatile natural gas prices above $11/MMBtu.',
      },
      {
        page: 15,
        heading: '4. Material Degradation & Supply Chain Resilience',
        text: 'Accelerated cycling tests over 12,000 thermal swings between 450 °C and 1,250 °C indicate less than 2.1% micro-cracking volume fraction in alumina-silicate refractory cores, with heating elements remaining the sole scheduled replacement component after 15 years. Crucially, refractory bricks rely on geographically diversified non-critical minerals, avoiding cobalt, nickel, and lithium supply bottlenecks.',
      },
    ],
    summary: {
      executiveSummary:
        'Solid-state refractory ceramic thermal buffers offer low-cost (<$22/kWh-th), long-duration storage for grids above 65% variable renewables. Achieving 91–94% efficiency for industrial steam dispatch and under 0.9% daily standby loss, hybridizing 120-hour thermal units with short-duration batteries reduces system balancing costs by 28–37%.',
      keyFindings: [
        'Industrial heat dispatch achieves 91–94% efficiency versus 58–66% for green hydrogen boilers.',
        'Electric-to-electric conversion via sCO2 Brayton cycles reaches 42–46%, ideal for multi-day peaking.',
        'Pairing 10-hour lithium-ion batteries with 120-hour thermal buffers lowers balancing costs by 28–37%.',
        'Refractory cores show <2.1% micro-cracking after 12,000 thermal cycles with zero critical-mineral constraints.',
      ],
      importantPoints: [
        'Daily standby loss stays below 0.9% at 1,150 °C with microporous silica insulation.',
        'Industrial corridors with gas above $11/MMBtu reach payback in approximately 4.1 years.',
        'Heating elements are the primary wear item, scheduled for replacement around year 15.',
      ],
      methodology:
        'Hourly dispatch optimization across 2020–2025 weather datasets in northern Germany, ERCOT, and Hokkaido, paired with accelerated 12,000-cycle refractory fatigue testing.',
      generatedAt: '2026-12-22T09:15:00.000Z',
    },
  },
  {
    id: 'doc_eval_frameworks_2026',
    title: 'Evaluating Retrieval-Augmented Agents in High-Stakes Workflows',
    authors: 'S. Patel, K. Novak',
    year: '2026',
    category: 'AI Evaluation',
    fileName: 'Evaluating_RAG_Agents_2026.md',
    fileType: 'MD',
    pages: 8,
    sections: [
      {
        page: 1,
        heading: '1. Why End-to-End Benchmarks Mask Retrieval Failure',
        text: 'Single-number QA accuracy conflates three distinct failure modes in RAG systems: missed evidence retrieval, misread context synthesis, and overconfident extrapolation beyond the source corpus. A system scoring 78% overall accuracy may retrieve the right passage 92% of the time yet silently contradict it during generation—or retrieve irrelevant passages 30% of the time and answer from parametric memory.',
      },
      {
        page: 3,
        heading: '2. The Triad Evaluation Protocol',
        text: 'Robust production monitoring decomposes every answer across three orthogonal metrics: Context Relevance (fraction of retrieved chunks strictly needed to answer the query), Grounded Faithfulness (fraction of atomic claims entailed by cited passages), and Answer Completeness (coverage of sub-questions posed by the researcher). Separating retrieval recall from synthesis fidelity allows engineers to target chunk-size tuning independently of prompting instructions.',
      },
      {
        page: 6,
        heading: '3. Abstention Calibration & User Trust',
        text: 'In legal, clinical, and financial review, a well-calibrated abstention ("The uploaded documents do not specify the dosage ceiling") is dramatically more valuable than a plausible guess. Prompting models with explicit abstention templates and surfacing cosine similarity scores alongside verbatim excerpts increases researcher error-detection rate from 54% to 89% during blinded usability trials.',
      },
    ],
    summary: {
      executiveSummary:
        'This technical note argues against single-number RAG benchmarks and introduces a decomposed evaluation protocol separating Context Relevance, Grounded Faithfulness, and Answer Completeness. Explicit abstention rules paired with verbatim source excerpts increase human error detection from 54% to 89%.',
      keyFindings: [
        'Overall QA accuracy hides whether errors originate in vector retrieval, chunk sizing, or parametric hallucination.',
        'Decomposing metrics into Context Relevance, Faithfulness, and Completeness enables targeted engineering fixes.',
        'Surfacing verbatim excerpts and similarity scores boosts user error detection from 54% to 89%.',
      ],
      importantPoints: [
        'Well-calibrated abstention prevents plausible but unsupported claims in high-stakes domains.',
        'Atomic claim decomposition helps detect subtle numeric contradictions inside fluent prose.',
      ],
      methodology:
        'Diagnostic error taxonomy across production RAG traces and blinded usability trials measuring researcher error-detection accuracy.',
      generatedAt: '2026-12-23T18:05:00.000Z',
    },
  },
];
