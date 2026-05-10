import { CardStore } from "../lib/store.js";
import { parseFrontmatter, extractLinks } from "../lib/parser.js";
import { formatCardList, formatSearchResult, formatCompactSearchResult } from "../lib/formatter.js";
import { MemexConfig } from "../lib/config.js";
import {
  EmbeddingCache,
  embedCards,
  cosineSimilarity,
  createEmbeddingProvider,
  type EmbeddingProvider,
} from "../lib/embeddings.js";
import { join } from "node:path";

const DEFAULT_LIMIT = 10;

export interface ManifestFilter {
  category?: string;
  tag?: string;
  author?: string;
  since?: string;   // YYYY-MM-DD
  before?: string;  // YYYY-MM-DD
}

interface SearchOptions {
  limit?: number;
  all?: boolean;
  config?: MemexConfig;
  memexHome?: string;
  semantic?: boolean;
  compact?: boolean;
  /** Override embedding provider (for testing). */
  _embeddingProvider?: EmbeddingProvider;
  filter?: ManifestFilter;
}

interface SearchResult {
  output: string;
  exitCode: number;
  totalCount?: number;
}

interface SearchCard {
  slug: string;
  store: CardStore;
  dirPrefix: string;
}

interface MetadataCard extends SearchCard {
  data: Record<string, unknown>;
  content: string;
  title: string;
}

interface PresentationCard extends MetadataCard {
  links: string[];
  firstParagraph: string;
}

export async function searchCommand(store: CardStore, query: string | undefined, options: SearchOptions = {}): Promise<SearchResult> {
  const storesToSearch: Array<{ store: CardStore; dirPrefix: string }> = [
    { store, dirPrefix: "cards" }
  ];

  if (options.all && options.config?.searchDirs && options.config.searchDirs.length > 0 && options.memexHome) {
    const archiveDir = join(options.memexHome, "archive");
    for (const searchDir of options.config.searchDirs) {
      const fullPath = join(options.memexHome, searchDir);
      const additionalStore = new CardStore(fullPath, archiveDir, store["nestedSlugs"]);
      const dirName = searchDir.split("/").pop() || searchDir;
      storesToSearch.push({ store: additionalStore, dirPrefix: dirName });
    }
  }

  const shouldPrefix = storesToSearch.length > 1;

  const allCards: SearchCard[] = [];
  for (const { store: s, dirPrefix } of storesToSearch) {
    const cards = await s.scanAll();
    for (const card of cards) {
      allCards.push({ slug: card.slug, store: s, dirPrefix });
    }
  }

  if (allCards.length === 0) return { output: "", exitCode: 0 };

  if (!query && !options.filter) {
    return listCards(allCards, shouldPrefix, options.limit);
  }

  const loadedCards = await loadMetadataCards(allCards);
  const filteredCards = options.filter
    ? loadedCards.filter((card) => matchesFilter(card.data, options.filter!))
    : loadedCards;
  if (filteredCards.length === 0) return { output: "", exitCode: 0 };

  if (query && options.semantic) {
    return semanticSearch(query, filteredCards, shouldPrefix, options);
  }

  if (!query) {
    return listLoadedCards(filteredCards, shouldPrefix, options.limit);
  }

  return keywordSearch(query, filteredCards, shouldPrefix, options);
}

function prefixedSlug(card: SearchCard, shouldPrefix: boolean): string {
  return shouldPrefix ? `${card.dirPrefix}/${card.slug}` : card.slug;
}

function normalizeLimit(rawLimit?: number): number {
  const limit = rawLimit ?? DEFAULT_LIMIT;
  return limit < 0 ? DEFAULT_LIMIT : limit;
}

async function listCards(cards: SearchCard[], shouldPrefix: boolean, rawLimit?: number): Promise<SearchResult> {
  const limit = normalizeLimit(rawLimit);
  const toProcess = limit > 0 ? cards.slice(0, limit) : [];
  const items = await Promise.all(toProcess.map(async (card) => {
    const raw = await card.store.readCard(card.slug);
    const { data } = parseFrontmatter(raw);
    return {
      slug: prefixedSlug(card, shouldPrefix),
      title: String(data.title || card.slug),
    };
  }));

  let output = formatCardList(items);
  if (cards.length > toProcess.length) {
    output += `\n\n(${toProcess.length} of ${cards.length} cards shown. Use \`memex search <keyword>\` to narrow results.)`;
  }
  return { output, exitCode: 0, totalCount: cards.length };
}

function listLoadedCards(cards: MetadataCard[], shouldPrefix: boolean, rawLimit?: number): SearchResult {
  const limit = normalizeLimit(rawLimit);
  const toProcess = limit > 0 ? cards.slice(0, limit) : [];
  const items = toProcess.map((card) => ({
    slug: prefixedSlug(card, shouldPrefix),
    title: card.title,
  }));

  let output = formatCardList(items);
  if (cards.length > toProcess.length) {
    output += `\n\n(${toProcess.length} of ${cards.length} cards shown. Use \`memex search <keyword>\` to narrow results.)`;
  }
  return { output, exitCode: 0, totalCount: cards.length };
}

async function loadMetadataCards(cards: SearchCard[]): Promise<MetadataCard[]> {
  return Promise.all(cards.map(async (card) => {
    const raw = await card.store.readCard(card.slug);
    const { data, content } = parseFrontmatter(raw);
    const title = String(data.title || card.slug);
    return {
      ...card,
      data,
      content,
      title,
    };
  }));
}

function toPresentationCard(card: MetadataCard): PresentationCard {
  const links = extractLinks(card.content);
  const paragraphs = card.content.trim().split(/\n\n+/);
  const firstParagraph = paragraphs[0]?.trim() || "";
  return {
    ...card,
    links,
    firstParagraph,
  };
}

function buildTokenRegexes(query: string): { escapedTokens: string[]; allMatchRegexes: RegExp[]; countRegexes: RegExp[]; lineRegex: RegExp } {
  const tokens = query.split(/\s+/).filter(Boolean);
  const escapedTokens = tokens.map((t) => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"));
  return {
    escapedTokens,
    allMatchRegexes: escapedTokens.map((t) => new RegExp(t, "i")),
    countRegexes: escapedTokens.map((t) => new RegExp(t, "gi")),
    lineRegex: new RegExp(escapedTokens[0], "i"),
  };
}

function toDateString(val: unknown): string {
  if (val instanceof Date) return val.toISOString().slice(0, 10);
  if (typeof val === "string") return val.slice(0, 10);
  return "";
}

function matchesFilter(data: Record<string, unknown>, filter: ManifestFilter): boolean {
  if (filter.category) {
    const val = data.category;
    if (typeof val !== "string" || val.toLowerCase() !== filter.category.toLowerCase()) {
      return false;
    }
  }

  if (filter.tag) {
    const needle = filter.tag.toLowerCase();
    const raw = data.tags ?? data.tag;
    if (raw == null) return false;

    let tags: string[];
    if (Array.isArray(raw)) {
      tags = raw.map((t) => String(t).trim().toLowerCase());
    } else {
      tags = String(raw).split(",").map((t) => t.trim().toLowerCase());
    }

    if (!tags.includes(needle)) return false;
  }

  if (filter.author) {
    const needle = filter.author.toLowerCase();
    const author = data.author;
    const source = data.source;
    const authorMatch = typeof author === "string" && author.toLowerCase() === needle;
    const sourceMatch = typeof source === "string" && source.toLowerCase() === needle;
    if (!authorMatch && !sourceMatch) return false;
  }

  if (filter.since) {
    const created = toDateString(data.created);
    const modified = toDateString(data.modified);
    if (!(created >= filter.since || modified >= filter.since)) return false;
  }

  if (filter.before) {
    const created = toDateString(data.created);
    const modified = toDateString(data.modified);
    const createdOk = created !== "" && created < filter.before;
    const modifiedOk = modified !== "" && modified < filter.before;
    if (!createdOk && !modifiedOk) return false;
  }

  return true;
}

async function keywordSearch(
  query: string,
  allCards: MetadataCard[],
  shouldPrefix: boolean,
  options: SearchOptions,
): Promise<SearchResult> {
  const limit = normalizeLimit(options.limit);
  const { allMatchRegexes, countRegexes, lineRegex } = buildTokenRegexes(query);

  const matchedCards: Array<{ card: MetadataCard; matchLine: string; matchCount: number }> = [];

  for (const card of allCards) {
    const searchText = card.title + "\n" + card.content;

    if (!allMatchRegexes.every((regex) => regex.test(searchText))) continue;

    let matchCount = 0;
    for (const regex of countRegexes) {
      const hits = searchText.match(regex);
      if (hits) matchCount += hits.length;
    }

    const bodyLines = card.content.split("\n");
    const matchLine = bodyLines.find((line) => lineRegex.test(line))?.trim() || "";
    matchedCards.push({ card, matchLine, matchCount });
  }

  if (matchedCards.length === 0) return { output: "", exitCode: 0 };

  matchedCards.sort((a, b) => b.matchCount - a.matchCount);
  const topCards = matchedCards.slice(0, limit);

  const results = topCards.map(({ card, matchLine }) => {
    if (options.compact) {
      return formatCompactSearchResult({
        slug: prefixedSlug(card, shouldPrefix),
        title: card.title,
        firstParagraph: "",
        matchLine: null,
        links: [],
      });
    }

    const presentation = toPresentationCard(card);
    const showMatchLine = matchLine && !presentation.firstParagraph.includes(matchLine) ? matchLine : null;
    return formatSearchResult({
      slug: prefixedSlug(card, shouldPrefix),
      title: card.title,
      firstParagraph: presentation.firstParagraph,
      matchLine: showMatchLine,
      links: presentation.links,
    });
  });

  return { output: results.join(options.compact ? "\n" : "\n\n"), exitCode: 0, totalCount: matchedCards.length };
}

async function semanticSearch(
  query: string,
  allCards: MetadataCard[],
  shouldPrefix: boolean,
  options: SearchOptions,
): Promise<SearchResult> {
  const limit = normalizeLimit(options.limit);
  if (limit === 0) return { output: "", exitCode: 0 };

  let provider: EmbeddingProvider;
  if (options._embeddingProvider) {
    provider = options._embeddingProvider;
  } else {
    try {
      provider = await createEmbeddingProvider({
        type: options.config?.embeddingProvider,
        openaiApiKey: options.config?.openaiApiKey,
        openaiBaseUrl: options.config?.openaiBaseUrl,
        openaiModel: options.config?.embeddingModel,
        azureOpenaiApiKey: options.config?.azureOpenaiApiKey,
        azureOpenaiApiKeyPath: options.config?.azureOpenaiApiKeyPath,
        azureOpenaiEndpoint: options.config?.azureOpenaiEndpoint,
        azureOpenaiDeployment: options.config?.embeddingModel,
        localModelPath: options.config?.localModelPath,
        ollamaModel: options.config?.ollamaModel,
        ollamaBaseUrl: options.config?.ollamaBaseUrl,
      });
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      return { output: message, exitCode: 1 };
    }
  }

  const memexHome = options.memexHome ?? "";
  const cache = new EmbeddingCache(memexHome, provider.model);
  await cache.load();

  for (const { store: s } of groupByStore(allCards)) {
    await embedCards(s, provider, cache);
  }
  await cache.save();

  const [queryVector] = await provider.embed([query]);

  const keywordScores = computeKeywordScores(query, allCards);
  const maxKw = keywordScores.size > 0 ? Math.max(...keywordScores.values()) : 0;

  const scored: Array<{ card: MetadataCard; score: number }> = [];

  for (const card of allCards) {
    const entry = cache.get(card.slug);
    if (!entry) continue;

    const semScore = cosineSimilarity(queryVector, entry.vector);
    const kwRaw = keywordScores.get(card.slug) ?? 0;
    const kwNormalized = maxKw > 0 ? kwRaw / maxKw : 0;
    const finalScore = kwRaw > 0
      ? 0.7 * semScore + 0.3 * kwNormalized
      : semScore;

    scored.push({ card, score: finalScore });
  }

  scored.sort((a, b) => b.score - a.score);
  const topCards = scored.slice(0, limit);

  const results = topCards.map(({ card, score }) => {
    if (options.compact) {
      return formatCompactSearchResult({
        slug: prefixedSlug(card, shouldPrefix),
        title: card.title,
        firstParagraph: "",
        matchLine: null,
        links: [],
      }, score);
    }

    const presentation = toPresentationCard(card);
    return formatSearchResult({
      slug: prefixedSlug(card, shouldPrefix),
      title: card.title,
      firstParagraph: presentation.firstParagraph,
      matchLine: null,
      links: presentation.links,
    });
  });

  return { output: results.join(options.compact ? "\n" : "\n\n"), exitCode: 0, totalCount: scored.length };
}

function computeKeywordScores(
  query: string,
  allCards: MetadataCard[],
): Map<string, number> {
  const scores = new Map<string, number>();
  const { allMatchRegexes, countRegexes } = buildTokenRegexes(query);

  for (const card of allCards) {
    const searchText = card.title + "\n" + card.content;

    if (!allMatchRegexes.every((regex) => regex.test(searchText))) continue;

    let matchCount = 0;
    for (const regex of countRegexes) {
      const hits = searchText.match(regex);
      if (hits) matchCount += hits.length;
    }

    scores.set(card.slug, matchCount);
  }

  return scores;
}

function groupByStore(
  allCards: SearchCard[],
): Array<{ store: CardStore; dirPrefix: string }> {
  const seen = new Set<CardStore>();
  const result: Array<{ store: CardStore; dirPrefix: string }> = [];
  for (const card of allCards) {
    if (!seen.has(card.store)) {
      seen.add(card.store);
      result.push({ store: card.store, dirPrefix: card.dirPrefix });
    }
  }
  return result;
}
