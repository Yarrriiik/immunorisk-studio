import { useEffect, useRef, useState, type FormEvent } from "react";
import type {
  Analysis,
  AnalysisPage,
  Calculation,
  Cohort,
  CohortSchema,
  Draft,
  Example,
  Input,
  Issue,
  ScenarioPreview,
  Session,
  Validation,
  User,
  OperationStatus,
  CaseDraft,
} from "./contracts";
import { api, post, ApiError, useSession } from "./api";
import { Scene, Dock, Mark } from "./Scene";
import { Landing } from "./Landing";
import { resultTitles, targets } from "./presentation";
import { Modal, Examples, FeatureEditor, Importer } from "./Forms";
import { InputQuality } from "./InputQuality";
import { StabilityPanel } from "./StabilityPanel";
import { StudyLimits } from "./StudyLimits";
import { Sensitivity } from "./Sensitivity";
import { ExplanationPanel } from "./ExplanationPanel";
import { ModelAnswers, ModelChooser, shortAnswer, versionTitle } from "./ModelVersions";
import { Prediction, PairPlot, number } from "./Prediction";
import { SnapshotSummary, SourceReview, SavedInputs, InputChanges } from "./Results";
import { filled, fingerprint, changes } from "./logic";
import { CaseLibrary, ImportDestination } from "./Cases";
import {
  SchemaMigration,
  OperationRecovery,
  ArchiveViewer,
} from "./Resilience";
import {
  forgetOperation,
  inputDigest,
  pendingOperations,
  rememberOperation,
  type PendingOperation,
} from "./operations";
import "./styles.css";
import "./living-structure.css";
import "./atlas.css";
import "./web.css";
import "./results.css";

function jumpTo(selector: string) {
  const target = document.querySelector<HTMLElement>(selector);
  if (!target) return;
  if (target.tabIndex < 0) target.tabIndex = -1;
  target.focus({ preventScroll: true });
  target.scrollIntoView({ block: "start" });
}

type Route = {
  screen: "home" | "studio" | "result" | "compare" | "history";
  id?: string;
  cohort?: Cohort["cohort"];
};
// Examples are optional. A failed request must not lock users out of their work.
function loadExamples(cohort: Input["cohort"]) {
  return api<Example[]>(`/examples?cohort=${cohort}`).catch(() => []);
}

function readRoute(): Route {
  const parts = location.hash.replace(/^#\/?/, "").split("/");
  if (
    parts[0] === "studio" &&
    ["sepsis", "peritonitis", "ihd", "il2_postcovid"].includes(parts[1])
  )
    return { screen: "studio", cohort: parts[1] as Cohort["cohort"] };
  if (
    ["result", "compare"].includes(parts[0]) &&
    /^[a-f0-9]{32}$/.test(parts[1])
  )
    return { screen: parts[0] as "result" | "compare", id: parts[1] };
  return { screen: parts[0] === "history" ? "history" : "home" };
}
const clone = <T,>(value: T): T => structuredClone(value);
const formatDate = (date: string) =>
  new Intl.DateTimeFormat("ru-RU", {
    dateStyle: "medium",
    timeStyle: "short",
  }).format(new Date(date));

export function App() {
  const [route, setRoute] = useState<Route>(readRoute),
    [cohorts, setCohorts] = useState<Cohort[]>([]),
    [selected, setSelected] = useState(0),
    [session, setSession] = useState<Session | null>(null),
    [booted, setBooted] = useState(false);
  const [schema, setSchema] = useState<CohortSchema | null>(null),
    [examples, setExamples] = useState<Example[]>([]),
    [input, setInput] = useState<Input | null>(null),
    [loaded, setLoaded] = useState(false),
    [result, setResult] = useState<Analysis | null>(null),
    [parent, setParent] = useState<Analysis | null>(null),
    [candidate, setCandidate] = useState<Input | null>(null),
    [preview, setPreview] = useState<ScenarioPreview | null>(null),
    [previewFingerprint, setPreviewFingerprint] = useState(""),
    [savedScenario, setSavedScenario] = useState<Analysis | null>(null);
  const [loadError, setLoadError] = useState("");
  const [loadAttempt, setLoadAttempt] = useState(0);
  const [pending, setPending] = useState(false),
    [error, setError] = useState(""),
    [checked, setChecked] = useState<{ source: Input; quality: Validation } | null>(null),
    [issues, setIssues] = useState<Issue[]>([]),
    [modal, setModal] = useState<
      | "method"
      | "login"
      | "examples"
      | "import"
      | "archives"
      | "cases"
      | "import-destination"
      | null
    >(null),
    [draftStatus, setDraftStatus] = useState(""),
    [recovery, setRecovery] = useState<Calculation | null>(null),
    [unfinished, setUnfinished] = useState<PendingOperation[]>([]);
  const [importValues, setImportValues] = useState<Input["values"] | null>(
    null,
  );
  // A first autosave assigns a server ID without changing the open editor.
  const [editorVersion, setEditorVersion] = useState(0);
  const caseTrigger = useRef<HTMLButtonElement>(null);
  const scenarioResult = useRef<HTMLHeadingElement>(null);
  useEffect(() => {
    if (preview) scenarioResult.current?.focus();
  }, [preview]);
  const caseIds = useRef<Record<string, string | null>>({});
  const caseCreation = useRef<{ id: string; signature: string } | null>(null);
  const [history, setHistory] = useState<AnalysisPage>({
      items: [],
      next_cursor: null,
    }),
    [historyCohort, setHistoryCohort] = useState(""),
    [historyQuery, setHistoryQuery] = useState(""),
    [start, setStart] = useState(""),
    [end, setEnd] = useState("");
  const [historyLoading, setHistoryLoading] = useState(false);
  const [historyFailed, setHistoryFailed] = useState(false);
  const [historyRetry, setHistoryRetry] = useState(0);
  const filtered = Boolean(historyCohort || historyQuery || start || end);
  const reversedDates = Boolean(start && end && start > end);
  const resetFilters = () => {
    setHistoryCohort("");
    setHistoryQuery("");
    setStart("");
    setEnd("");
  };
  const [theme, setTheme] = useState(
      () => localStorage.getItem("immunorisk-theme") ?? "light",
    ),
    [reduced, setReduced] = useState(
      () => localStorage.getItem("immunorisk-motion") === "reduced",
    ),
    [light, setLight] = useState(() => matchMedia("(pointer:coarse)").matches),
    [skin, setSkin] = useState(true),
    [paused, setPaused] = useState(false),
    [settings, setSettings] = useState(false);
  const versions = useRef<Record<string, number>>({}),
    drafts = useRef<Record<string, Input>>({}),
    savedDrafts = useRef<Record<string, string>>({}),
    draftFailure = useRef<unknown>(null),
    queue = useRef(Promise.resolve()),
    draftTimer = useRef<ReturnType<typeof setTimeout> | null>(null),
    inputRef = useRef<Input | null>(null),
    loadedRef = useRef(false);
  const needsMigration =
    route.screen === "studio" &&
    !!input &&
    !!schema &&
    input.contract_hash !== schema.contract_hash;
  const profileFilled =
    input && schema
      ? filled(
          Object.fromEntries(
            Object.entries(input.values).filter(([name]) =>
              schema.features.some((field) => field.name === name),
            ),
          ),
        )
      : 0;
  const flushRef = useRef<() => Promise<void>>(async () => {});
  const currentPreview =
    !!preview && !!candidate && previewFingerprint === fingerprint(candidate);
  inputRef.current = input;
  loadedRef.current = loaded;

  const report = (e: unknown) => {
    if (e instanceof ApiError) {
      setError(
        e.message +
          (e.detail.request_id ? ` · запрос ${e.detail.request_id}` : ""),
      );
      setIssues(e.detail.issues ?? []);
    } else
      setError(
        e instanceof Error ? e.message : "Сервер недоступен. Повторите запрос.",
      );
  };
  const work = async (fn: () => Promise<void>) => {
    setPending(true);
    setChecked(null);
    setError("");
    setIssues([]);
    try {
      await fn();
    } catch (e) {
      report(e);
    } finally {
      setPending(false);
    }
  };
  const acceptSession = (s: Session | null) => {
    useSession(s);
    setSession(s);
  };
  const clearPrivate = () => {
    setInput(null);
    inputRef.current = null;
    setCandidate(null);
    setSchema(null);
    setExamples([]);
    setResult(null);
    setParent(null);
    setPreview(null);
    setSavedScenario(null);
    setHistory({ items: [], next_cursor: null });
    setHistoryCohort("");
    setHistoryQuery("");
    setStart("");
    setEnd("");
    setHistoryLoading(false);
    setIssues([]);
    setRecovery(null);
    versions.current = {};
    drafts.current = {};
    savedDrafts.current = {};
    draftFailure.current = null;
    setUnfinished([]);
    caseIds.current = {};
    caseCreation.current = null;
    setImportValues(null);
    setLoaded(false);
    setDraftStatus("");
    setModal(null);
  };

  useEffect(() => {
    const refresh = () =>
      setUnfinished(session ? pendingOperations(session.user.username) : []);
    refresh();
    window.addEventListener("storage", refresh);
    return () => window.removeEventListener("storage", refresh);
  }, [session?.user.username]);
  useEffect(() => {
    let live = true;
    Promise.all([
      api<Cohort[]>("/cohorts"),
      api<Session>("/auth/session").catch((e) => {
        if (e instanceof ApiError && e.status === 401) return null;
        throw e;
      }),
    ])
      .then(([c, s]) => {
        if (live) {
          setCohorts(c);
          acceptSession(s);
        }
      })
      .catch(report)
      .finally(() => {
        if (live) setBooted(true);
      });
    const routeChanged = () => {
      flushRef
        .current()
        .then(() => setRoute(readRoute()))
        .catch(report);
    };
    window.addEventListener("hashchange", routeChanged);
    return () => {
      live = false;
      window.removeEventListener("hashchange", routeChanged);
    };
  }, []);
  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    document.documentElement.classList.toggle("no-motion", reduced);
    localStorage.setItem("immunorisk-theme", theme);
    localStorage.setItem("immunorisk-motion", reduced ? "reduced" : "full");
  }, [theme, reduced]);
  useEffect(() => {
    document.body.dataset.screen =
      route.screen === "studio" ? "input" : route.screen;
    const main = document.querySelector("main");
    main?.focus({ preventScroll: true });
    window.scrollTo({ top: 0, behavior: "instant" });
    if (!document.documentElement.classList.contains("no-motion") && !matchMedia("(prefers-reduced-motion:reduce)").matches)
      main?.animate([{ opacity: 0.45 }, { opacity: 1 }], { duration: 260 });
  }, [route]);

  const saveDraft = (snapshot: Input) => {
    if (schema && snapshot.contract_hash !== schema.contract_hash)
      throw new Error(
        "Сначала подтвердите перенос профиля в обновлённую схему.",
      );
    drafts.current[snapshot.cohort] = clone(snapshot);
    queue.current = queue.current
      .then(async () => {
        setDraftStatus("Сохраняем черновик…");
        const saved = await api<Draft>(`/drafts/${snapshot.cohort}`, {
          method: "PUT",
          body: JSON.stringify({
            input: snapshot,
            expected_version: versions.current[snapshot.cohort] ?? 0,
          }),
        });
        versions.current[snapshot.cohort] = saved.version;
        caseIds.current[snapshot.cohort] = saved.id ?? null;
        savedDrafts.current[snapshot.cohort] = fingerprint(saved.input);
        draftFailure.current = null;
        setDraftStatus("Черновик сохранён");
      })
      .catch((e) => {
        draftFailure.current = e;
        setDraftStatus("Черновик не сохранён");
        report(e);
      });
    return queue.current;
  };
  const flushDraft = async () => {
    if (
      needsMigration &&
      inputRef.current &&
      savedDrafts.current[inputRef.current.cohort] !==
        fingerprint(inputRef.current)
    )
      throw new Error(
        "Сначала подтвердите перенос профиля. Исходные значения остаются в форме.",
      );
    if (draftTimer.current) {
      clearTimeout(draftTimer.current);
      draftTimer.current = null;
      if (inputRef.current && loadedRef.current && session)
        await saveDraft(clone(inputRef.current));
    }
    await queue.current;
    if (draftFailure.current) throw draftFailure.current;
  };
  flushRef.current = flushDraft;
  useEffect(() => {
    if (!input || !session || !loaded || route.screen !== "studio") return;
    drafts.current[input.cohort] = clone(input);
    if (needsMigration) {
      setDraftStatus("Ожидает подтверждения переноса · оригинал сохранён");
      return;
    }
    if (savedDrafts.current[input.cohort] === fingerprint(input)) {
      setDraftStatus("Черновик сохранён");
      return;
    }
    setDraftStatus("Изменения в черновике");
    const snapshot = clone(input);
    draftTimer.current = setTimeout(() => {
      draftTimer.current = null;
      saveDraft(snapshot);
    }, 900);
    return () => {
      if (draftTimer.current) {
        clearTimeout(draftTimer.current);
        draftTimer.current = null;
      }
    };
  }, [input, loaded, session, route.screen, needsMigration]);
  useEffect(() => {
    if (!session || route.screen !== "studio") return;
    const protectUnsavedDraft = (event: BeforeUnloadEvent) => {
      const current = inputRef.current;
      if (
        loadedRef.current &&
        current &&
        savedDrafts.current[current.cohort] !== fingerprint(current)
      ) {
        event.preventDefault();
        event.returnValue = "";
      }
    };
    window.addEventListener("beforeunload", protectUnsavedDraft);
    return () =>
      window.removeEventListener("beforeunload", protectUnsavedDraft);
  }, [session, route.screen]);
  const go = async (next: Route) => {
    try {
      await flushDraft();
    } catch (e) {
      report(e);
      return;
    }
    setError("");
    setIssues([]);
    setModal(null);
    location.hash =
      next.screen === "home"
        ? "/"
        : next.screen === "studio"
          ? `/studio/${next.cohort}`
          : next.id
            ? `/${next.screen}/${next.id}`
            : `/${next.screen}`;
    setRoute(next);
  };
  const open = () =>
    work(async () => {
      if (!booted) return;
      if (!session) {
        const s = await post<Session>("/auth/demo");
        clearPrivate();
        acceptSession(s);
      }
      await go({
        screen: "studio",
        cohort: cohorts[selected]?.cohort ?? "sepsis",
      });
    });

  useEffect(() => {
    if (!booted || !session) return;
    let live = true;
    setLoadError("");
    const failLoad = (cause: unknown) => {
      if (!live) return;
      setDraftStatus("");
      setLoadError(
        cause instanceof Error ? cause.message : "Не удалось загрузить данные.",
      );
    };
    if (route.screen === "studio" && route.cohort) {
      const cohort = route.cohort;
      setLoaded(false);
      setSchema(null);
      setInput(null);
      setRecovery(null);
      setPreview(null);
      setDraftStatus("Загружаем черновик…");
      Promise.all([
        api<CohortSchema>(`/cohorts/${cohort}/schema`),
        loadExamples(cohort),
        drafts.current[cohort] && versions.current[cohort] !== undefined
          ? Promise.resolve(null)
          : api<Draft>(`/drafts/${cohort}`).catch((e) => {
              if (e instanceof ApiError && e.status === 404) return null;
              throw e;
            }),
      ])
        .then(([s, e, d]) => {
          if (!live) return;
          setSchema(s);
          setExamples(e);
          const cached = drafts.current[cohort];
          if (d) {
            versions.current[cohort] = d.version;
            caseIds.current[cohort] = d.id ?? null;
            savedDrafts.current[cohort] = fingerprint(d.input);
          }
          const restored: Input = cached ??
            d?.input ??
            e[0]?.input ?? {
              cohort,
              case_id: "CASE-" + crypto.randomUUID().slice(0, 8),
              contract_hash: s.contract_hash,
              revision: 0,
              values: {},
              reference: { sofa: null },
            };
          setInput(clone(restored));
          setSelected(
            Math.max(
              0,
              cohorts.findIndex((c) => c.cohort === cohort),
            ),
          );
          setLoaded(true);
          setDraftStatus(
            d || cached
              ? "Черновик восстановлен"
              : e.length
                ? "Синтетический пример загружен"
                : "Новый кейс",
          );
        })
        .catch(failLoad);
    } else if (
      (route.screen === "result" || route.screen === "compare") &&
      route.id
    ) {
      setResult(null);
      setPreview(null);
      setSavedScenario(null);
      setCandidate(null);
      setParent(null);
      setSchema(null);
      api<Analysis>(`/analyses/${route.id}`)
        .then(async (r) => {
          const [s, e, p] = await Promise.all([
            api<CohortSchema>(`/cohorts/${r.snapshot.input.cohort}/schema`),
            loadExamples(r.snapshot.input.cohort),
            r.parent_id
              ? api<Analysis>(`/analyses/${r.parent_id}`)
              : Promise.resolve(null),
          ]);
          if (!live) return;
          setResult(r);
          setParent(p);
          setSchema(s);
          setExamples(e);
          setCandidate(clone(r.snapshot.input));
          setSelected(
            Math.max(
              0,
              cohorts.findIndex((c) => c.cohort === r.snapshot.input.cohort),
            ),
          );
        })
        .catch(failLoad);
    }
    return () => {
      live = false;
    };
  }, [
    route.screen,
    route.id,
    route.cohort,
    booted,
    session?.user.username,
    loadAttempt,
  ]);

  const historyUrl = (cursor?: string) => {
    const params = new URLSearchParams({ limit: "20" });
    if (historyCohort) params.set("cohort", historyCohort);
    if (historyQuery) params.set("q", historyQuery);
    if (cursor) params.set("cursor", cursor);
    if (start) params.set("start", new Date(start + "T00:00:00").toISOString());
    // The inclusive API bound has microsecond precision, unlike Date.
    if (end)
      params.set(
        "end",
        new Date(end + "T23:59:59.999")
          .toISOString()
          .replace("999Z", "999999Z"),
      );
    return "/analyses?" + params;
  };
  useEffect(() => {
    if (route.screen !== "history" || !session) return;
    setHistoryFailed(false);
    if (reversedDates) {
      setHistoryLoading(false);
      setHistory({ items: [], next_cursor: null });
      return;
    }
    let live = true;
    setHistoryLoading(true);
    setHistory({ items: [], next_cursor: null });
    const timer = setTimeout(
      () =>
        api<AnalysisPage>(historyUrl())
          .then((p) => {
            if (live) setHistory(p);
          })
          .catch(() => {
            if (live) setHistoryFailed(true);
          })
          .finally(() => {
            if (live) setHistoryLoading(false);
          }),
      200,
    );
    return () => {
      live = false;
      clearTimeout(timer);
    };
  }, [
    route.screen,
    session?.user.username,
    historyCohort,
    historyQuery,
    historyRetry,
    start,
    end,
  ]);

  const updateInput = (next: Input) => {
    drafts.current[next.cohort] = clone(next);
    setInput(next);
    setChecked(null);
    setIssues([]);
    setError("");
    setRecovery(null);
  };
  const acceptDraft = (saved: Draft) => {
    setEditorVersion((version) => version + 1);
    versions.current[saved.input.cohort] = saved.version;
    caseIds.current[saved.input.cohort] = saved.id ?? null;
    savedDrafts.current[saved.input.cohort] = fingerprint(saved.input);
    draftFailure.current = null;
    updateInput(clone(saved.input));
    setDraftStatus("Черновик сохранён");
  };
  const createCase = async (next: Input) => {
    await flushDraft();
    if (route.screen !== "studio" || input?.cohort !== next.cohort) {
      const active = await api<Draft>(`/drafts/${next.cohort}`).catch(
        (cause) => {
          if (cause instanceof ApiError && cause.status === 404) return null;
          throw cause;
        },
      );
      versions.current[next.cohort] = active?.version ?? 0;
    }
    const signature = fingerprint(next);
    if (caseCreation.current?.signature !== signature)
      caseCreation.current = {
        id: crypto.randomUUID().replaceAll("-", ""),
        signature,
      };
    const saved = await post<Draft>("/cases", {
      id: caseCreation.current.id,
      input: next,
      expected_version: versions.current[next.cohort] ?? 0,
    });
    caseCreation.current = null;
    acceptDraft(saved);
    setModal(null);
    if (route.screen !== "studio" || route.cohort !== next.cohort)
      await go({ screen: "studio", cohort: next.cohort });
  };
  const openCaseLibrary = () =>
    work(async () => {
      await flushDraft();
      setModal("cases");
    });
  const dropOperation = (key: string) => {
    forgetOperation(key);
    setUnfinished(session ? pendingOperations(session.user.username) : []);
  };
  const prepareOperation = async (
    data: Input,
    parentId?: string,
    previewId?: string,
  ) => {
    if (!session) throw new Error("Войдите в аккаунт.");
    const kind = parentId ? "scenario" : "analysis";
    const inputHash = kind === "analysis" ? await inputDigest(data) : undefined;
    const existing = pendingOperations(session.user.username).find(
      (entry) =>
        entry.kind === kind &&
        entry.cohort === data.cohort &&
        (kind !== "analysis" ||
          !entry.draftId ||
          entry.draftId === caseIds.current[data.cohort]) &&
        entry.parentId === parentId,
    );
    if (
      existing &&
      (existing.inputHash !== inputHash || existing.previewId !== previewId)
    )
      throw new Error(
        "Есть неподтверждённый расчёт с другим входом. Сначала проверьте его в панели восстановления.",
      );
    const entry =
      existing ??
      ({
        key: crypto.randomUUID(),
        owner: session.user.username,
        kind,
        cohort: data.cohort,
        inputHash,
        parentId,
        previewId,
        draftId:
          kind === "analysis"
            ? (caseIds.current[data.cohort] ?? undefined)
            : undefined,
        createdAt: new Date().toISOString(),
      } as PendingOperation);
    rememberOperation(entry);
    setUnfinished(pendingOperations(session.user.username));
    return entry;
  };
  const sendOperation = async (
    entry: PendingOperation,
    data: Input | { preview_id: string },
  ) => {
    try {
      return await post<Calculation>(
        entry.kind === "analysis"
          ? "/analyses"
          : `/analyses/${entry.parentId}/scenarios`,
        data,
        entry.key,
      );
    } catch (cause) {
      if (cause instanceof ApiError && cause.status === 422)
        dropOperation(entry.key);
      throw cause;
    }
  };
  const repeatOriginal = async (
    entry: PendingOperation,
  ): Promise<OperationStatus> => {
    if (!session || entry.owner !== session.user.username)
      throw new Error("Операция относится к другому аккаунту.");
    let data: Input | { preview_id: string };
    if (entry.kind === "analysis") {
      const draft = await api<Draft | CaseDraft>(
        entry.draftId ? `/cases/${entry.draftId}` : `/drafts/${entry.cohort}`,
      );
      if ((await inputDigest(draft.input)) !== entry.inputHash)
        throw new Error(
          "Сохранённый черновик изменился. Другой профиль не будет отправлен под старым идентификатором. Проверьте историю перед завершением попытки.",
        );
      data = draft.input;
    } else data = { preview_id: entry.previewId! };
    const calculation = await sendOperation(entry, data);
    return { status: calculation.persistence, calculation };
  };
  const calculate = () =>
    work(async () => {
      if (!input) return;
      await flushDraft();
      const entry = await prepareOperation(input);
      const calculation = await sendOperation(entry, input);
      if (calculation.persistence === "pending_retry") {
        setRecovery(calculation);
        return;
      }
      setRecovery(null);
      dropOperation(entry.key);
      await go({ screen: "result", id: calculation.analysis.id });
    });
  const editSnapshot = (record: Analysis, compare = false) =>
    work(async () => {
      const inp = clone(record.snapshot.input);
      if (compare) inp.model_mode = "both";
      inp.revision++;
      await createCase(inp);
    });
  const previewScenario = () =>
    work(async () => {
      if (!result || !candidate) return;
      const sig = fingerprint(candidate);
      const p = await post<ScenarioPreview>(
        `/analyses/${result.id}/scenarios/preview`,
        { input: candidate },
      );
      setPreview(p);
      setPreviewFingerprint(sig);
      setSavedScenario(null);
      setRecovery(null);
    });
  const saveScenario = () =>
    work(async () => {
      if (!result || !preview || !currentPreview) return;
      const entry = await prepareOperation(
        preview.snapshot.input,
        result.id,
        preview.preview_id,
      );
      const saved = await sendOperation(entry, {
        preview_id: preview.preview_id,
      });
      if (saved.persistence === "pending_retry") {
        setRecovery(saved);
        return;
      }
      dropOperation(entry.key);
      setSavedScenario(saved.analysis);
      setRecovery(null);
    });
  const logout = () =>
    work(async () => {
      await flushDraft();
      await post("/auth/logout");
      acceptSession(null);
      clearPrivate();
      await go({ screen: "home" });
    });
  const restoreDraft = () =>
    work(async () => {
      if (!input) return;
      const saved = await api<Draft>(`/drafts/${input.cohort}`);
      acceptDraft(saved);
      setDraftStatus("Черновик восстановлен");
    });
  const validation = () =>
    work(async () => {
      if (!input) return;
      const v = await post<Validation>("/inputs/validate", input);
      setChecked(v.valid ? { source: input, quality: v } : null);
      setIssues(v.issues);
      setDraftStatus(
        v.valid
          ? `Профиль готов к расчёту · заполнено признаков: ${v.filled_count}`
          : "Проверьте ошибки в профиле",
      );
    });
  const loading = (message: string) => (
    <section className="workspace">
      {loadError ? (
        <>
          <p role="alert">{loadError}</p>
          <div className="result-actions">
            <button
              className="primary"
              onClick={() => setLoadAttempt((n) => n + 1)}
            >
              Повторить загрузку
            </button>
            <button
              className="secondary"
              onClick={() => go({ screen: "history" })}
            >
              К истории
            </button>
          </div>
        </>
      ) : (
        <p role="status">{message}</p>
      )}
    </section>
  );
  const nav = (active: string) => (
    <nav className="work-nav" aria-label="Разделы студии">
      <button
        onClick={() =>
          go({
            screen: "studio",
            cohort: cohorts[selected]?.cohort ?? "sepsis",
          })
        }
        aria-current={active === "analysis" ? "page" : undefined}
      >
        Анализ
      </button>
      <button
        onClick={() => go({ screen: "history" })}
        aria-current={active === "history" ? "page" : undefined}
      >
        История
      </button>
      <button
        onClick={() => setModal("examples")}
        disabled={!examples.length || needsMigration}
      >
        Примеры
      </button>
      <button onClick={() => setModal("method")}>Методология</button>
      <button
        onClick={session?.user.username.startsWith("demo:") ? () => setModal("login") : logout}
        disabled={pending}
      >
        Выйти
      </button>
    </nav>
  );
  const exports = (r: Analysis) => (
    <div className="export-links" aria-label="Экспорт снимка">
      {["pdf", "csv", "json"].map((format) => (
        <a
          className="secondary"
          key={format}
          href={`/api/v1/analyses/${r.id}/export?format=${format}`}
        >
          {" "}
          {format.toUpperCase()} ↓
        </a>
      ))}
    </div>
  );
  const notice = (
    <div className="demo-note">
      {session?.user.username.startsWith("demo:")
        ? "Учебная сессия с синтетическими примерами."
        : "Локальное исследование. Используйте обезличенный идентификатор кейса."}{" "}
      Ответ модели не является клинической рекомендацией.
    </div>
  );

  return (
    <>
      <header className="header">
        <button
          className="brand"
          onClick={() => go({ screen: "home" })}
          aria-label="Immunorisk Studio — главная"
        >
          <span className="brand-mark">
            <Mark />
          </span>
          <span>
            IMMUNORISK<span className="brand-studio">STUDIO</span>
          </span>
        </button>
        <span className="header-caption">ДАННЫЕ / МОДЕЛИ / ИССЛЕДОВАНИЕ</span>
        <nav className="header-nav" aria-label="Главная навигация">
          <button onClick={() => setModal("method")}>О проекте</button>
          <button
            className="nav-open"
            onClick={route.screen === "studio" && input && schema
              ? () => jumpTo(".form-submit")
              : open}
            disabled={pending || !booted}
          >
            {route.screen === "studio" && input && schema ? "К расчёту ↓" : "В студию ↗"}
          </button>
          <button
            onClick={() => setModal("login")}
            disabled={!booted}
            aria-label={session ? "Сменить аккаунт" : "Войти в аккаунт"}
          >
            {session ? "Аккаунт" : "Войти"}
          </button>
          <button
            onClick={() => setSettings(!settings)}
            aria-expanded={settings}
            aria-label="Настройки просмотра"
          >
            ◐
          </button>
        </nav>
      </header>
      <Scene
        cohort={selected}
        screen={route.screen}
        filled={input && schema ? profileFilled / schema.features.length : 1}
        changed={
          !!candidate &&
          !!result &&
          changes(result.snapshot.input.values, candidate.values).length > 0
        }
        light={light}
        skin={skin}
        paused={paused}
      />
      {settings && (
        <aside className="preview-controls" aria-label="Настройки просмотра">
          <span className="preview-label">Настройки просмотра</span>
          <div className="theme-switch" role="group" aria-label="Цветовая тема">
            <button
              onClick={() => setTheme("light")}
              aria-pressed={theme === "light"}
            >
              Светлая
            </button>
            <button
              onClick={() => setTheme("dark")}
              aria-pressed={theme === "dark"}
            >
              Тёмная
            </button>
          </div>
          <label className="motion-toggle">
            <input
              type="checkbox"
              checked={reduced}
              onChange={(e) => setReduced(e.target.checked)}
            />
            Меньше движения
          </label>
          <label className="motion-toggle">
            <input
              type="checkbox"
              checked={light}
              onChange={(e) => setLight(e.target.checked)}
            />
            Лёгкая графика
          </label>
          <label className="motion-toggle">
            <input
              type="checkbox"
              checked={skin}
              onChange={(e) => setSkin(e.target.checked)}
            />
            Полупрозрачная оболочка
          </label>
          <button className="text-link" onClick={() => setSettings(false)}>
            Закрыть настройки
          </button>
        </aside>
      )}
      <main id="main" tabIndex={-1} aria-busy={pending || !booted}>
        {session &&
          !pending &&
          unfinished.map((entry) => (
            <OperationRecovery
              key={entry.key}
              entry={entry}
              cohorts={cohorts}
              repeat={repeatOriginal}
              forget={() => dropOperation(entry.key)}
              resolved={async (record) => {
                dropOperation(entry.key);
                setRecovery(null);
                await go({ screen: "result", id: record.id });
              }}
            />
          ))}
        <div className="sr-only" aria-live="polite">
          {pending ? "Выполняем запрос" : draftStatus}
        </div>
        {error && modal !== "login" && (
          <div className="global-error" role="alert">
            <p>{error}</p>
            <button onClick={() => setError("")} aria-label="Скрыть сообщение">
              ×
            </button>
          </div>
        )}
        {route.screen === "home" && (
          <Landing
            cohorts={cohorts}
            index={selected}
            select={setSelected}
            open={open}
            method={() => setModal("method")}
            paused={paused}
            pause={() => setPaused(!paused)}
          />
        )}
        {!booted && route.screen !== "home" && (
          <p className="workspace" role="status">
            Восстанавливаем сессию…
          </p>
        )}
        {booted && route.screen !== "home" && !session && (
          <section className="workspace">
            <div className="work-heading">
              <span className="label">ЛОКАЛЬНАЯ ЛАБОРАТОРИЯ</span>
              <h1>Откройте исследование.</h1>
              <p>
                Начните с синтетического профиля или войдите с аккаунтом
                исходного приложения.
              </p>
            </div>
            <div className="result-actions">
              <button className="primary" onClick={open} disabled={pending}>
                Открыть локальную сессию ↗
              </button>
              <button className="secondary" onClick={() => setModal("login")}>
                Войти в аккаунт
              </button>
            </div>
          </section>
        )}
        {route.screen === "studio" &&
          session &&
          (!schema || !input ? (
            loading("Загружаем профиль…")
          ) : (
            <section className="workspace">
              <div className="work-top">
                <span className="breadcrumb">
                  Студия / Анализ / {cohorts[selected]?.display_name}
                </span>
                <span className="case-status">{draftStatus}</span>
              </div>
              <div className="work-layout">
                {nav("analysis")}
                <div>
                  <div className="work-heading">
                    <span className="label">01 / ПРОФИЛЬ ИССЛЕДОВАНИЯ</span>
                    <h1>Данные кейса.</h1>
                    <p>Введите показатели, загрузите файл или откройте учебный пример.</p>
                  </div>
                  {notice}
                  {examples.length < 2 && (
                    <p role="status">
                      {examples.length
                        ? "Доступен один учебный пример."
                        : "Учебные примеры недоступны."}{" "}
                      Можно ввести показатели вручную или импортировать файл.
                    </p>
                  )}
                  {needsMigration && (
                    <SchemaMigration
                      key={input.contract_hash}
                      schema={schema}
                      source={input}
                      version={versions.current[input.cohort] ?? 0}
                      applied={(saved) => {
                        acceptDraft(saved);
                        setDraftStatus("Профиль перенесён · оригинал в архиве");
                      }}
                    />
                  )}
                  <div className="profile-meta">
                    <label className="field">
                      <span className="field-label">Направление</span>
                      <select
                        value={input.cohort}
                        disabled={pending}
                        onChange={(e) => {
                          const cohort = e.target.value as Cohort["cohort"];
                          if (cohort !== input.cohort) {
                            void work(() => go({ screen: "studio", cohort }));
                          }
                        }}
                      >
                        {cohorts.map((c) => (
                          <option value={c.cohort} key={c.cohort}>
                            {c.display_name}
                            {!c.available ? " · недоступна" : ""}
                          </option>
                        ))}
                      </select>
                    </label>
                    <label className="field">
                      <span className="field-label">Идентификатор кейса</span>
                      <input
                        type="text"
                        value={input.case_id}
                        maxLength={100}
                        disabled={pending || needsMigration}
                        onChange={(e) =>
                          updateInput({
                            ...input,
                            case_id: e.target.value,
                            revision: input.revision + 1,
                          })
                        }
                      />
                    </label>
                  </div>
                  <div className="input-actions">
                    <button
                      className="secondary"
                      disabled={pending}
                      ref={caseTrigger}
                      onClick={openCaseLibrary}
                    >
                      Кейсы / переключить
                    </button>
                    <button
                      className="secondary"
                      disabled={pending || needsMigration}
                      onClick={() => setModal("import")}
                    >
                      Импорт ↓
                    </button>
                    <button
                      className="text-link"
                      disabled={pending || needsMigration || !examples.length}
                      onClick={() => setModal("examples")}
                    >
                      Синтетический пример ↗
                    </button>
                  </div>
                  <details className="draft-tools">
                    <summary>Черновик и архивы</summary>
                    <button
                      className="text-link"
                      onClick={restoreDraft}
                      disabled={pending}
                    >
                      Загрузить сохранённый черновик
                    </button>
                    <button
                      type="button"
                      className="text-link"
                      onClick={() => setModal("archives")}
                    >
                      Архивы переноса
                    </button>
                  </details>
                  <ModelChooser
                    cohort={cohorts[selected]}
                    input={input}
                    change={updateInput}
                    disabled={pending || needsMigration}
                  />
                  <p className="units-note">
                    Не знаете значение, единицу или код? Оставьте поле пустым. Ноль участвует в расчёте.
                  </p>
                  <form
                    onSubmit={(e) => {
                      e.preventDefault();
                      calculate();
                    }}
                  >
                    <FeatureEditor
                      key={editorVersion + (input.model_mode ?? "original")}
                      experimentFields={cohorts[selected].versions?.features}
                      schema={schema}
                      input={input}
                      change={updateInput}
                      disabled={pending || needsMigration}
                      issues={issues}
                    />
                    {cohorts[selected]?.task === "regression" && (
                      <label className="field reference-input">
                        <span className="field-label">
                          Наблюдаемая SOFA, баллы (необязательно)
                        </span>
                        <input
                          type="number"
                          aria-describedby="sofa-reference-note"
                          min={0}
                          max={24}
                          step="any"
                          value={input.reference.sofa ?? ""}
                          disabled={pending || needsMigration}
                          onChange={(e) =>
                            updateInput({
                              ...input,
                              revision: input.revision + 1,
                              reference: {
                                sofa:
                                  e.target.value === ""
                                    ? null
                                    : Number(e.target.value),
                              },
                            })
                          }
                        />
                        <span className="field-note" id="sofa-reference-note">
                          От 0 до 24. Введите известный балл только для сравнения с прогнозом. Модель его не получит.
                        </span>
                      </label>
                    )}
                    {issues
                      .filter((i) => !i.field || i.severity === "warning")
                      .map((i, n) => (
                        <p
                          key={n}
                          className={
                            i.severity === "error"
                              ? "field-error"
                              : "field-note"
                          }
                        >
                          {i.field && `${i.field}: `}
                          {i.message}
                        </p>
                      ))}
                    <div className="form-submit" role="group" aria-label="Расчёт профиля" tabIndex={-1}>
                      <button
                        type="submit"
                        className="primary"
                        disabled={
                          pending ||
                          needsMigration ||
                          !cohorts[selected]?.available ||
                          (!!input.model_mode && input.model_mode !== "original" &&
                            !cohorts[selected].versions?.features.length)
                        }
                      >
                        {pending
                          ? "Расчёт…"
                          : recovery
                            ? "Повторить сохранение"
                            : "Получить результат"}{" "}
                        ↗
                      </button>
                      <button
                        type="button"
                        className="secondary"
                        disabled={pending || needsMigration}
                        onClick={validation}
                      >
                        Проверить профиль
                      </button>
                      <span className="field-note">
                        Проверка не создаёт запись. «Получить результат» сохранит показатели и прогноз в истории.
                      </span>
                    </div>
                  </form>
                  {checked?.source === input && <InputQuality quality={checked.quality} edit={updateInput}
                    input={input} available={cohorts[selected].versions?.features} />}
                  {recovery?.persistence === "pending_retry" && (
                    <div className="recovery" role="status">
                      <h3>Ответ вычислен, сохранение ожидает повтора.</h3>
                      <ModelAnswers snapshot={recovery.snapshot} />
                      <p>{recovery.message}</p>
                      <p className="field-note">
                        ID расчёта {recovery.calculation_id}
                      </p>
                    </div>
                  )}
                </div>
                <aside className="summary">
                  <div className="summary-art">
                    <Dock compact />
                  </div>
                  <span className="label">ЗАПОЛНЕНО В ПРОФИЛЕ</span>
                  <div className="summary-count">
                    <b>{profileFilled}</b>
                    <span> / {schema.features.length}</span>
                  </div>
                  <div className="meter">
                    <div
                      style={{
                        width: `${(profileFilled / schema.features.length) * 100}%`,
                      }}
                    />
                  </div>
                  <p>
                    Заполненность профиля не показывает точность прогноза.
                  </p>
                  <div className="summary-note">
                    <span className="label">КАК ДОБАВИТЬ ПОЛЕ</span>
                    <p>
                      Введите название в поиске и нажмите «Добавить». Технический минимум для каждой модели — {schema.min_present_features} {schema.min_present_features === 1 ? "поле" : "поля"}.
                    </p>
                  </div>
                  <div className="summary-note">
                    <span className="label">СЕССИЯ</span>
                    <p>{session.user.display_name}</p>
                    <p>
                      {session.user.username.startsWith("demo:")
                        ? "Черновики и история доступны при возвращении в этот браузер до выхода из сессии."
                        : "Черновики и история сохранены в вашем аккаунте."}
                    </p>
                  </div>
                </aside>
              </div>
            </section>
          ))}
        {route.screen === "result" &&
          session &&
          (!result ? (
            loading("Загружаем сохранённый снимок…")
          ) : (
            <section className="workspace">
              <div className="work-top">
                <span className="breadcrumb">
                  Студия / {result.snapshot.input.case_id}
                </span>
                <span className="case-status">
                  {result.kind === "scenario" ? "Сценарий" : "Исходный анализ"}{" "}
                  · сохранён
                </span>
              </div>
              <div className="result-layout">
                {nav("analysis")}
                <div className="result-main">
                  <div className="result-head">
                    <div className="work-heading">
                      <span className="label">02 / {cohorts[selected]?.display_name} · {versionTitle(result.snapshot)}</span>
                      <h1>{resultTitles[result.snapshot.prediction.task]}</h1>
                    </div>
                    <span className="result-meta">
                      {formatDate(result.snapshot.created_at)}
                    </span>
                  </div>
                  {notice}
                  {result.snapshot.experiment ? (
                    <ModelAnswers snapshot={result.snapshot} />
                  ) : <div className="result-stage">
                    <Prediction answer={result.snapshot.prediction} />
                    <div className="result-art">
                      <Dock compact />
                      <span className="label">ПРОФИЛЬ / СНИМОК ВХОДА</span>
                    </div>
                  </div>}
                  <StudyLimits key={result.id} cohort={result.snapshot.input.cohort} mode={result.snapshot.input.model_mode} />
                  <nav className="result-jumps" aria-label="Разделы результата">
                    <button onClick={() => jumpTo(".result-head")}>Прогноз ↑</button>
                    {!!result.snapshot.quality.reports?.length &&
                      <button onClick={() => jumpTo(".result-main .input-quality")}>Качество данных</button>}
                    <button onClick={() => jumpTo(".result-main .explain")}>Вклады</button>
                    <button onClick={() => jumpTo(".sensitivity")}>График</button>
                    {parent && <button onClick={() => jumpTo(".parent-comparison")}>Разница</button>}
                    <button onClick={() => jumpTo(".saved-inputs")}>Показатели</button>
                    <button onClick={() => jumpTo(".result-main .export-links")}>Скачать</button>
                  </nav>
                  <div className="result-actions">
                    <button
                      className="primary"
                      onClick={() => go({ screen: "compare", id: result.id })}
                    >
                      Сравнить сценарий ↗
                    </button>
                    {result.snapshot.input.model_mode !== "both" && !!cohorts[selected]?.versions?.features.length && (
                      <button className="secondary" disabled={pending} onClick={() => editSnapshot(result, true)}>
                        Сравнить модели на копии
                      </button>
                    )}
                    <button
                      className="secondary"
                      onClick={() => editSnapshot(result)}
                    >
                      Редактировать копию входа
                    </button>
                  </div>
                  <p className="field-note">
                    Сценарий меняет показатели при тех же моделях. Копия открывается в новом черновике.
                  </p>
                  <StabilityPanel key={"stability-" + result.id} snapshot={result.snapshot} />
                  <SnapshotSummary snapshot={result.snapshot} />
                  {exports(result)}
                  <p className="field-note">
                    PDF — отчёт для чтения, CSV — таблица, JSON — данные расчёта.
                    {parent && " В файлах есть сценарий и расчёт, на основе которого он создан."}
                  </p>
                  <InputQuality quality={result.snapshot.quality} />
                  <ExplanationPanel key={result.id} snapshot={result.snapshot} />
                  <Sensitivity key={"curve-" + result.id} analysis={result}
                    openScenario={() => go({ screen: "compare", id: result.id })} />
                  {parent && (
                    <div className="parent-comparison">
                      <h3>{parent.kind === "scenario" ? "Сравнение с предыдущим сценарием" : "Сравнение с исходным анализом"}</h3>
                      {result.snapshot.input.model_mode === "both" && <h3>CatBoost</h3>}
                      <PairPlot
                        before={parent.snapshot.prediction}
                        after={result.snapshot.prediction}
                      />
                      {result.snapshot.input.model_mode === "both" && parent.snapshot.experiment && result.snapshot.experiment && <>
                        <h3>{result.snapshot.experiment.name}</h3>
                        <PairPlot before={parent.snapshot.experiment.prediction} after={result.snapshot.experiment.prediction} />
                      </>}
                      <InputChanges
                        units={{ ...parent.snapshot.quality.units, ...result.snapshot.quality.units }}
                        before={parent.snapshot.input.values}
                        after={result.snapshot.input.values}
                        normalized
                      />
                      <button
                        className="text-link"
                        onClick={() => go({ screen: "result", id: parent.id })}
                      >
                        {parent.kind === "scenario" ? "Открыть предыдущий сценарий" : "Открыть исходный снимок"} ↗
                      </button>
                    </div>
                  )}
                  <div className="result-details">
                    <SavedInputs
                      key={result.id}
                      units={result.snapshot.quality.units}
                      values={result.snapshot.input.values}
                    />
                    <div>
                      <h3>О расчёте</h3>
                      <details className="model-details">
                        <summary>Идентификаторы модели и снимка</summary>
                        <p>ID: {result.id}</p>
                        <p>Версия {result.snapshot.input.model_mode === "experimental" ? result.snapshot.experiment?.name : "CatBoost"} · {result.snapshot.model.id}</p>
                        {result.snapshot.input.model_mode === "both" && result.snapshot.experiment && (
                          <p>Версия {result.snapshot.experiment.name} · {result.snapshot.experiment.id}</p>
                        )}
                        <p>Схема: {result.snapshot.model.contract_hash}</p>
                      </details>
                      <p>
                        Разница между прогнозами не интерпретируется как эффект
                        лечения.
                      </p>
                      <button
                        className="secondary"
                        onClick={() => setModal("method")}
                      >
                        Методология
                      </button>
                    </div>
                  </div>
                </div>
              </div>
            </section>
          ))}
        {route.screen === "compare" &&
          session &&
          (!result || !candidate || !schema ? (
            loading("Загружаем сравнение…")
          ) : (
            <section className="workspace compare-workspace">
              <div className="work-top">
                <span className="breadcrumb">
                  Студия / {result.snapshot.input.case_id} / Сравнение
                </span>
                <button
                  className="secondary"
                  onClick={() => go({ screen: "result", id: result.id })}
                >
                  К результату ↗
                </button>
              </div>
              <div className="work-heading">
                <span className="label">03 / ПОВТОРНЫЙ ПРОГНОЗ</span>
                <h1>
                  Сравнение сценария.
                </h1>
                <p>
                  {versionTitle(result.snapshot)} · Измените показатели и пересчитайте прогноз.
                  В историю попадёт только сохранённый сценарий. Исходная запись останется без изменений.
                </p>
              </div>
              {notice}
              <div className="scenario-visual">
                <div className="scenario-art">
                  <Dock compact />
                </div>
                <div>
                  <span className="label">
                    {currentPreview ? "ИЗМЕНЁННЫЕ ПОКАЗАТЕЛИ" : "ПРАВКИ ФОРМЫ"}
                  </span>
                  <p>
                    {currentPreview
                      ? preview!.changed_features.length
                      : changes(result.snapshot.input.values, candidate.values)
                          .length}
                  </p>
                  <span className="field-note">
                    из {schema.features.length} признаков схемы
                  </span>
                </div>
              </div>
              <div className="comparison">
                <section className="compare-column">
                  <h2>{result.kind === "scenario" ? "Исходный сценарий" : "Исходный анализ"}</h2>
                  {result.snapshot.input.model_mode === "both" && <p>CatBoost</p>}
                  <Prediction answer={result.snapshot.prediction} compact />
                  {result.snapshot.input.model_mode === "both" && result.snapshot.experiment && <>
                    <p>{result.snapshot.experiment.name}</p>
                    <Prediction answer={result.snapshot.experiment.prediction} compact />
                  </>}
                  <p className="compare-small">
                    Неизменяемый снимок ·{" "}
                    {formatDate(result.snapshot.created_at)}
                  </p>
                </section>
                <section className="compare-column">
                  <h2>Новый профиль</h2>
                  <button type="button" className="text-link" onClick={() => jumpTo("#scenario-fields")}>
                    Перейти к полям сценария ↓
                  </button>
                  {currentPreview && !preview!.changed_features.length && (
                    <p className="field-note">Значения совпадают с исходными. Измените поле в форме ниже и повторите расчёт.</p>
                  )}
                  <p>Заполнено полей в профиле: {filled(candidate.values)}</p>
                  <div className="scenario-actions">
                    <button
                      className="primary"
                      onClick={previewScenario}
                      disabled={pending}
                    >
                      {pending ? "Расчёт…" : "Пересчитать"} ↗
                    </button>
                    <button
                      className="secondary"
                      onClick={() => {
                        setIssues([]);
                        setError("");
                        setCandidate(clone(result.snapshot.input));
                        setPreview(null);
                        setSavedScenario(null);
                        setRecovery(null);
                      }}
                      disabled={pending}
                    >
                      Сбросить изменения
                    </button>
                  </div>
                </section>
                <section className="compare-column">
                  <h2 ref={scenarioResult} tabIndex={-1}>Новый результат</h2>
                  {currentPreview ? (
                    <>
                      {result.snapshot.input.model_mode === "both" && <p>CatBoost</p>}
                      <Prediction
                        answer={preview!.snapshot.prediction}
                        compact
                      />
                      <SourceReview snapshot={preview!.snapshot} />
                      {preview!.snapshot.input.model_mode === "both" && preview!.snapshot.experiment && <>
                        <p>{preview!.snapshot.experiment.name}</p>
                        <Prediction answer={preview!.snapshot.experiment.prediction} compact />
                      </>}
                      <p className="compare-small">
                        {savedScenario
                          ? "Сценарий сохранён в истории."
                          : "Предпросмотр · ещё не сохранён."}
                      </p>
                    </>
                  ) : (
                    <div className="pair-wait">
                      {preview
                        ? "Вход изменён. Пересчитайте сценарий."
                        : "Ожидает пересчёта"}
                    </div>
                  )}
                  <button
                    className="secondary"
                    disabled={!currentPreview || !!savedScenario || pending}
                    onClick={saveScenario}
                  >
                    {savedScenario
                      ? "Сценарий сохранён"
                      : recovery
                        ? "Повторить сохранение"
                        : "Сохранить сценарий"}
                  </button>
                  {savedScenario && (
                    <button
                      className="text-link"
                      onClick={() =>
                        go({ screen: "result", id: savedScenario.id })
                      }
                    >
                      Открыть сохранённый сценарий ↗
                    </button>
                  )}
                </section>
              </div>
              <StudyLimits key={result.id} cohort={result.snapshot.input.cohort} scenario />
              {currentPreview && result.snapshot.input.model_mode === "both" && <h3>CatBoost</h3>}
              {currentPreview && (
                <PairPlot
                  before={result.snapshot.prediction}
                  after={preview!.snapshot.prediction}
                />
              )}
              {currentPreview && result.snapshot.input.model_mode === "both" && result.snapshot.experiment && preview!.snapshot.experiment && <>
                <h3>{result.snapshot.experiment.name}</h3>
                <PairPlot before={result.snapshot.experiment.prediction} after={preview!.snapshot.experiment.prediction} />
              </>}
              <InputChanges
                units={{ ...result.snapshot.quality.units, ...(currentPreview ? preview!.snapshot.quality.units : {}) }}
                before={result.snapshot.input.values}
                after={
                  currentPreview
                    ? preview!.snapshot.input.values
                    : candidate.values
                }
                normalized={currentPreview}
                names={currentPreview ? preview!.changed_features : undefined}
              />
              <div className="scenario-editor">
                {currentPreview && <StabilityPanel key={preview!.preview_id + "-stability"} snapshot={preview!.snapshot} />}
                {currentPreview && <InputQuality quality={preview!.snapshot.quality} />}
                {currentPreview && <ExplanationPanel key={preview!.preview_id} snapshot={preview!.snapshot} />}
                <h2 id="scenario-fields" tabIndex={-1}>Изменить входные данные</h2>
                <p className="field-note">После пересчёта вы увидите новый прогноз. Чтобы оставить его в истории, нажмите «Сохранить сценарий».</p>
                {candidate.shared_only && <p>В сравнении участвуют только общие поля. Остальные сохраняются в профиле.</p>}
                <FeatureEditor
                  schema={schema}
                  experimentFields={cohorts[selected].versions?.features}
                  input={candidate}
                  change={(next) => {
                    setIssues([]);
                    setError("");
                    setCandidate(next);
                    setSavedScenario(null);
                    setRecovery(null);
                  }}
                  disabled={pending}
                  issues={issues}
                />
                <button type="button" className="primary" disabled={pending} onClick={previewScenario}>
                  Рассчитать и показать прогноз ↑
                </button>
                <button type="button" className="text-link back-to-comparison" onClick={() => jumpTo(".comparison")}>
                  К сравнению ↑
                </button>
              </div>
              {issues
                .filter((i) => !i.field)
                .map((i, n) => (
                  <p key={n} className="field-error">
                    {i.message}
                  </p>
                ))}
              <p className="comparison-note">
                Версии моделей остаются прежними. Изменение прогноза не доказывает эффект лечения.
              </p>
              {recovery?.persistence === "pending_retry" && (
                <p className="recovery" role="status">
                  {recovery.message}
                </p>
              )}
            </section>
          ))}
        {route.screen === "history" && session && (
          <section className="workspace">
            <div className="work-top">
              <span className="breadcrumb">Студия / История</span>
              <span className="case-status">{session.user.display_name}</span>
            </div>
            <div className="result-layout">
              {nav("history")}
              <div>
                <div className="work-heading">
                  <span className="label">СОХРАНЁННЫЕ СНИМКИ</span>
                  <h1>История исследования.</h1>
                  <p>Откройте кейс по названию, чтобы увидеть расчёт на момент сохранения или скачать отчёт. Правки черновика сюда не попадают.</p>
                </div>
                {notice}
                <div className="history-filters">
                  <label className="field">
                    <span className="field-label">Направление</span>
                    <select
                      value={historyCohort}
                      onChange={(e) => setHistoryCohort(e.target.value)}
                    >
                      <option value="">Все направления</option>
                      {cohorts.map((c) => (
                        <option key={c.cohort} value={c.cohort}>
                          {c.display_name}
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="field">
                    <span className="field-label">Найти кейс</span>
                    <input
                      type="search"
                      value={historyQuery}
                      onChange={(e) => setHistoryQuery(e.target.value)}
                      maxLength={100}
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">С даты</span>
                    <input
                      type="date"
                      value={start}
                      onChange={(e) => setStart(e.target.value)}
                    />
                  </label>
                  <label className="field">
                    <span className="field-label">По дату</span>
                    <input
                      type="date"
                      value={end}
                      aria-invalid={reversedDates}
                      aria-describedby={reversedDates ? "date-error" : undefined}
                      onChange={(e) => setEnd(e.target.value)}
                    />
                  </label>
                </div>
                {filtered && (
                  <button className="text-link" onClick={resetFilters}>Сбросить фильтры</button>
                )}
                {reversedDates && <p role="alert" id="date-error" className="field-error">
                  Дата окончания раньше даты начала. Проверьте период.
                </p>}
                {historyFailed && <div role="alert">
                  <p>Не удалось загрузить историю.</p>
                  <button className="secondary" onClick={() => setHistoryRetry(n => n + 1)}>Повторить загрузку</button>
                </div>}
                {history.items.map((r) => (
                  <div className="history-row" key={r.id}>
                    <button onClick={() => go({ screen: "result", id: r.id })}>
                      {r.snapshot.input.case_id} ↗
                    </button>
                    <span>
                      {r.kind === "scenario" ? "Сценарий" : "Исходный анализ"} ·{" "}
                      {
                        cohorts.find(
                          (c) => c.cohort === r.snapshot.input.cohort,
                        )?.display_name
                      }
                    </span>
                    <span>{versionTitle(r.snapshot)}<br />{shortAnswer(r.snapshot)}</span>
                    <time dateTime={r.snapshot.created_at}>
                      {formatDate(r.snapshot.created_at)}
                    </time>
                  </div>
                ))}
                {historyLoading && <p role="status">Загружаем историю…</p>}
                {!historyLoading && !historyFailed && !reversedDates && !history.items.length && (
                  <div className="history-empty">
                    {filtered ? <p role="status">Записи не найдены. Измените или сбросьте фильтры.</p> : <>
                      <p>Здесь появятся ваши расчёты и сохранённые сценарии.</p>
                      <button className="primary" onClick={open}>
                        Открыть студию ↗
                      </button>
                    </>}
                  </div>
                )}
                {history.next_cursor && (
                  <button
                    className="secondary"
                    disabled={pending}
                    onClick={() =>
                      work(async () => {
                        const page = await api<AnalysisPage>(
                          historyUrl(history.next_cursor!),
                        );
                        // Filters or the session may have changed during pagination.
                        setHistory((current) =>
                          current === history
                            ? {
                                items: [...current.items, ...page.items],
                                next_cursor: page.next_cursor,
                              }
                            : current,
                        );
                      })
                    }
                  >
                    Загрузить ещё
                  </button>
                )}
              </div>
            </div>
          </section>
        )}
      </main>
      <footer className="footer">
        <span>Учебная исследовательская система</span>
        <span>Локальное выполнение · четыре направления</span>
      </footer>
      {modal === "method" && (
        <Modal title="О методе" close={() => setModal(null)}>
          <p>
            Immunorisk Studio — учебная среда исследования табличных данных.
            По умолчанию используется CatBoost. При наличии локальных моделей можно выбрать экспериментальную версию или сравнить ответы обеих на одном профиле.
          </p>
          <ul>
            {cohorts.map((c) => (
              <li key={c.cohort}>
                {c.display_name} — {targets[c.task].toLocaleLowerCase("ru")}, полей CatBoost: {c.feature_count}.
              </li>
            ))}
          </ul>
          <p>
            В схемах сепсиса и перитонита есть повторные измерения. В схеме ИБС
            есть показатели из более поздней точки. Эти расчёты не подтверждают,
            что исход можно предсказать заранее.
          </p>
          <p>
            При ИБС один из классов представлен всего 13 примерами из 101.
            В данных по постковиду заполненность полей зависит от группы.
            Модель может учитывать сам факт пропуска.
          </p>
          <p>
            Формы используют точные названия из схем. Неоднозначные короткие
            имена не подставляются автоматически. Единицы измерения и словари
            категорий ещё требуют предметной проверки.
          </p>
          <p>
            Снимок содержит вход, ответ, дату, схему и идентификатор всех
            артефактов модели. История и экспорт читают сохранённый снимок.
          </p>
          <p>
            Наличие хотя бы одного признака позволяет технически вызвать модель.
            Частично заполненный профиль не гарантирует надёжный прогноз.
            Исторические метрики проекта не доказывают клиническую валидацию.
          </p>
          <p>
            Вероятности отражают ответ классификатора, а не уверенность врача.
            Сценарии не устанавливают причинную связь и не оценивают
            эффективность лечения.
          </p>
        </Modal>
      )}
      {modal === "examples" && (
        <Modal title="Синтетические примеры" close={() => setModal(null)}>
          <Examples
            examples={examples}
            apply={(e) => {
              work(async () => {
                await createCase({ ...clone(e.input), model_mode: input?.model_mode, shared_only: input?.shared_only, revision: 0 });
              });
            }}
          />
        </Modal>
      )}
      {modal === "import" && schema && input && (
        <Modal title="Импорт профиля" close={() => setModal(null)}>
          <Importer
            schema={schema}
            chooseDestination
            apply={(values) => {
              setImportValues(values);
              setModal("import-destination");
            }}
          />
        </Modal>
      )}
      {modal === "cases" && schema && input && (
        <Modal
          title="Кейсы и черновики"
          returnFocus={caseTrigger}
          close={() => {
            if (!pending) setModal(null);
          }}
        >
          <CaseLibrary
            schema={schema}
            current={input}
            select={async (identifier) => {
              setPending(true);
              try {
                await flushDraft();
                const saved = await post<Draft>(
                  `/cases/${identifier}/select?cohort=${input.cohort}`,
                  { expected_version: versions.current[input.cohort] ?? 0 },
                );
                acceptDraft(saved);
                setModal(null);
              } finally {
                setPending(false);
              }
            }}
            create={async (name, duplicate) => {
              setPending(true);
              try {
                await createCase({
                  ...clone(input),
                  case_id: name,
                  revision: 0,
                  values: duplicate
                    ? clone(input.values)
                    : Object.fromEntries(
                        schema.features
                          .filter((field) =>
                            Object.hasOwn(input.values, field.name),
                          )
                          .map((field) => [field.name, ""]),
                      ),
                  contract_hash: duplicate
                    ? input.contract_hash
                    : schema.contract_hash,
                  reference: duplicate
                    ? clone(input.reference)
                    : { sofa: null },
                });
              } finally {
                setPending(false);
              }
            }}
          />
        </Modal>
      )}
      {modal === "import-destination" && input && importValues && (
        <Modal
          title="Куда импортировать показатели?"
          close={() => {
            if (!pending) setModal(null);
          }}
        >
          <ImportDestination
            current={input}
            busy={pending}
            apply={async (name) => {
              await work(async () => {
                if (name)
                  await createCase({
                    ...input,
                    case_id: name,
                    revision: 0,
                    values: importValues,
                    reference: { sofa: null },
                  });
                else {
                  await flushDraft();
                  const next = {
                    ...input,
                    revision: input.revision + 1,
                    values: importValues,
                  };
                  await saveDraft(next);
                  if (draftFailure.current) throw draftFailure.current;
                  const saved = await api<Draft>(`/drafts/${input.cohort}`);
                  acceptDraft(saved);
                  setModal(null);
                }
                setImportValues(null);
              });
            }}
          />
        </Modal>
      )}
      {modal === "archives" && input && (
        <Modal
          title="Исходные профили до переноса"
          close={() => setModal(null)}
        >
          <ArchiveViewer cohort={input.cohort} />
        </Modal>
      )}
      {modal === "login" && (
        <Modal
          title={session ? "Аккаунт и сессия" : "Войти в студию"}
          close={() => {
            if (pending) return;
            setError("");
            setModal(null);
          }}
        >
          {session && (
            <div className="account-summary">
              <p>{session.user.display_name}</p>
              <p className="field-note">
                {session.user.username.startsWith("demo:")
                  ? "После выхода или смены аккаунта вы потеряете доступ к истории и черновикам этой учебной сессии. Скачайте нужные отчёты заранее."
                  : "История веб-версии хранится отдельно от истории Streamlit."}
              </p>
              {session.user.username.startsWith("demo:") && (
                <button className="primary" onClick={() => setModal(null)} disabled={pending}>
                  Остаться в студии
                </button>
              )}
              <button className="secondary" onClick={logout} disabled={pending}>
                Выйти из сессии
              </button>
            </div>
          )}
          {session && (
            <ProfileForm
              user={session.user}
              pending={pending}
              save={(display_name, specialization) =>
                work(async () => {
                  const user = await api<User>("/profile", {
                    method: "PATCH",
                    body: JSON.stringify({ display_name, specialization }),
                  });
                  acceptSession({ ...session, user });
                })
              }
            />
          )}{" "}
          {error && (
            <p className="error-banner" role="alert">
              {error}
            </p>
          )}
          <LoginForm
            pending={pending}
            login={(username, password) =>
              work(async () => {
                await flushDraft();
                const s = await post<Session>("/auth/login", {
                  username,
                  password,
                });
                clearPrivate();
                acceptSession(s);
                setModal(null);
                await go({
                  screen: "studio",
                  cohort: cohorts[selected]?.cohort ?? "sepsis",
                });
              })
            }
          />
          <p className="field-note">
            Используются существующие логин и пароль из локального приложения.
            Файл пользователей и его история не изменяются.
          </p>
          {!session && (
            <button
              className="text-link"
              onClick={() => {
                setModal(null);
                open();
              }}
            >
              Начать с синтетических примеров ↗
            </button>
          )}
        </Modal>
      )}
    </>
  );
}
function LoginForm({
  pending,
  login,
}: {
  pending: boolean;
  login: (username: string, password: string) => void;
}) {
  const [username, setUsername] = useState(""),
    [password, setPassword] = useState("");
  return (
    <form
      className="login-form"
      onSubmit={(e: FormEvent) => {
        e.preventDefault();
        login(username, password);
        setPassword("");
      }}
    >
      <label className="field">
        <span className="field-label">Логин</span>
        <input
          type="text"
          autoComplete="username"
          required
          value={username}
          onChange={(e) => setUsername(e.target.value)}
          maxLength={100}
        />
      </label>
      <label className="field">
        <span className="field-label">Пароль</span>
        <input
          type="password"
          autoComplete="current-password"
          required
          value={password}
          onChange={(e) => setPassword(e.target.value)}
          maxLength={1024}
        />
      </label>
      <button className="primary" disabled={pending}>
        {pending ? "Входим…" : "Войти"}
      </button>
    </form>
  );
}
function ProfileForm({
  user,
  pending,
  save,
}: {
  user: User;
  pending: boolean;
  save: (name: string, specialization: string | null) => void;
}) {
  const [name, setName] = useState(user.display_name),
    [specialization, setSpecialization] = useState(user.specialization ?? "");
  return (
    <form
      className="login-form"
      onSubmit={(e) => {
        e.preventDefault();
        save(name, specialization || null);
      }}
    >
      <h3>Профиль веб-студии</h3>
      <label className="field">
        <span className="field-label">Имя для отображения</span>
        <input
          type="text"
          required
          maxLength={100}
          value={name}
          onChange={(e) => setName(e.target.value)}
        />
      </label>
      <label className="field">
        <span className="field-label">Специализация</span>
        <input
          type="text"
          maxLength={100}
          value={specialization}
          onChange={(e) => setSpecialization(e.target.value)}
        />
      </label>
      <button className="secondary" disabled={pending}>
        Сохранить профиль
      </button>
    </form>
  );
}
