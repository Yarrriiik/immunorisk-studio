import { chromium } from "playwright-core";
import assert from "node:assert/strict";
import { join } from "node:path";
import { mkdirSync, readFileSync } from "node:fs";

const [port, tmp, ...only] = process.argv.slice(2);
assert(/^\d+$/.test(port));
const url = "http://127.0.0.1:" + port;
const out = ".web-runtime/browser-qa";
mkdirSync(out, { recursive: true });
const browser = await chromium.launch({
  channel: process.env.QA_BROWSER || "chrome",
  headless: true,
});
const failures = [];
const tests = {};
let p;
const b = (name, root = p) =>
  root.getByRole("button", { name, exact: typeof name === "string" });
const click = async (name, root = p) => b(name, root).click();
const text = (name) => p.getByText(name, { exact: typeof name === "string" });
const label = (name) => p.getByLabel(name, { exact: typeof name === "string" });
const dialog = () => p.getByRole("dialog");
const shot = async (name) =>
  p.screenshot({ path: join(out, name + ".png"), animations: "disabled" });
// A section crop can extend beyond the viewport. Keep the sticky menu at
// its natural position for these crops only, never for viewport checks.
const crop = (locator, name) => locator.screenshot({
  path: join(out, name + ".png"),
  animations: "disabled",
  style: ".result-jumps { position: static !important; }",
});
const home = () => click(/главная/);
const go = async () => {
  await p.goto(url);
  await b(/Открыть студию —/).waitFor();
};
const open = async () => {
  await click(/Открыть студию —/);
  await b(/Получить результат/).waitFor();
};
const close = async () => {
  await click("Закрыть панель");
  await dialog().waitFor({ state: "hidden" });
};
const calc = async () => {
  await click(/Получить результат/);
  await b(/Сравнить сценарий/).waitFor();
};
const noOverflow = async () =>
  assert.equal(
    await p.evaluate(() => document.documentElement.scrollWidth - innerWidth),
    0,
    "Page wider than viewport",
  );

const profile = () => label("Идентификатор кейса");
const age = () => p.getByRole("textbox", { name: "Возраст", exact: true });
const waitSaved = async () =>
  p.locator(".case-status").filter({ hasText: "Черновик сохранён" }).waitFor();
const demo = async (variant) => {
  await click("Примеры");
  await click(variant, dialog());
  await dialog().waitFor({ state: "hidden" });
};
tests.landing = async () => {
  await shot("landing");
  await noOverflow();
  await click("О проекте");
  await close();
  await click(/Метод и ограничения/);
  await p.keyboard.press("Escape");
  await click("Настройки просмотра");
  await click("Светлая");
  await click("Тёмная");
  assert.equal(await p.locator("html").getAttribute("data-theme"), "dark");
  await shot("dark");
  for (const name of [
    "Меньше движения",
    "Лёгкая графика",
    "Полупрозрачная оболочка",
  ]) {
    await label(name).click();
    await label(name).click();
  }
  await click("Закрыть настройки");
  await click(/Остановить движение/);
  await click(/Продолжить движение/);
  for (const group of ["Направление исследования", "Этап исследования"]) {
    for (const el of await p
      .getByRole("group", { name: group })
      .getByRole("button")
      .all()) {
      await el.click();
      assert.equal(await el.getAttribute("aria-pressed"), "true");
    }
  }
  for (const name of [
    /Открыть направление/,
    /Исследовать пример/,
    /В студию/,
  ]) {
    await click(name);
    await profile().waitFor();
    await home();
  }
  await click("Сменить аккаунт");
  await click("Выйти из сессии");
  await click("Войти в аккаунт");
  await click(/Начать с синтетических/);
  await profile().waitFor();
};
tests.demo = async () => {
  await open();
  await shot("profile");
  await click("Методология");
  await text(/Модель может учитывать сам факт пропуска/).waitFor();
  await close();
  await click("Проверить профиль");
  await calc();
  await text("6,33").first().waitFor();
  await text(/Неполный профиль/).first().waitFor();
  await text("Возраст (лет)").first().waitFor();
  await shot("result");
  for (const [title, target] of [
    ["Качество данных", ".input-quality"], ["Вклады", ".explain"],
    ["График", ".sensitivity"], ["Показатели", ".saved-inputs"],
    ["Скачать", ".export-links"], ["Прогноз ↑", ".result-head"],
  ]) {
    await click(title, p.locator(".result-jumps"));
    await p.locator(target + ":focus").waitFor();
  }
  await click(/Сравнить сценарий/);
  await click(/Перейти к полям сценария/);
  await click("К сравнению ↑");
  await p.locator(".comparison:focus").waitFor();
  await click(/К результату/);
  await click(/Сравнить сценарий/);
  await age().fill("42");
  await click("Сбросить изменения");
  assert.equal(await age().inputValue(), "4.03");
  await age().fill("65,5");
  await click(/Пересчитать/);
  await text("6,01").first().waitFor();
  await shot("comparison");
  await click("Сохранить сценарий");
  await click(/Открыть сохранённый/);
  await p.getByText("Сравнение с исходным анализом").waitFor();
  for (const ext of ["PDF", "CSV", "JSON"]) {
    const [file] = await Promise.all([
      p.waitForEvent("download"),
      p.getByRole("link", { name: new RegExp(ext) }).click(),
    ]);
    const data = readFileSync(await file.path());
    assert(data.length > 100);
    if (ext === "PDF") assert.equal(data.slice(0, 4).toString(), "%PDF");
    if (ext === "JSON")
      assert.equal(
        JSON.parse(data).parent.snapshot.input.values["Возраст"],
        4.03,
      );
  }
  await click("История");
  await p.locator(".history-row").nth(1).waitFor();
  await shot("history");
  await p.locator(".history-row button").first().click();
  await text("Сравнение с исходным анализом").waitFor();
};

tests.account = async () => {
  await click("Войти в аккаунт");
  await label("Логин").fill("qa_researcher");
  await label("Пароль").fill("synthetic-qa-only");
  await click("Войти", dialog());
  await text("СХЕМА ОБНОВИЛАСЬ").waitFor();
  await p.locator(".migration-confirm input").first().check();
  await click("Сохранить оригинал и перенести профиль");
  await b("Сохранить оригинал и перенести профиль").waitFor({
    state: "hidden",
  });
  await text("Черновик и архивы").click();
  await click("Архивы переноса");
  await dialog().locator("summary").first().click();
  await Promise.all([
    p.waitForEvent("download"),
    text(/Скачать оригинал/).click(),
  ]);
  await close();
  await click("Сменить аккаунт");
  await label("Имя для отображения").fill("Контрольный профиль");
  await label("Специализация").fill("QA");
  await click("Сохранить профиль");
  await text("Контрольный профиль").first().waitFor();
  await close();
  await p.reload();
  await click("Сменить аккаунт");
  assert.equal(
    await label("Имя для отображения").inputValue(),
    "Контрольный профиль",
  );
  await click("Выйти из сессии");
  await dialog().waitFor({ state: "hidden" });
  await b("Войти в аккаунт").waitFor();
};
tests.cases = async () => {
  await open();
  await profile().fill("Тест-А");
  await age().fill("24");
  await click("Кейсы / переключить");
  await text("Создать новый кейс или копию").click();
  await label("Обезличенный ID нового кейса").fill("Тест-Б");
  await click("Копия текущего кейса");
  await dialog().waitFor({ state: "hidden" });
  assert.equal(await age().inputValue(), "24");
  await age().fill("48");
  await click("Кейсы / переключить");
  await text("Создать новый кейс или копию").click();
  await click("Новый пустой кейс");
  await dialog().waitFor({ state: "hidden" });
  assert.equal(await age().inputValue(), "");
  await click("Кейсы / переключить");
  await label("Найти сохранённый кейс").fill("тест-а");
  await click(/Тест-А/, dialog());
  await dialog().waitFor({ state: "hidden" });
  assert.equal(await age().inputValue(), "24");
  await text("Черновик и архивы").click();
  await click("Загрузить сохранённый черновик");
  await p.locator("main[aria-busy=false]").waitFor();
  await p.reload();
  assert.equal(await age().inputValue(), "24");
  await text("Черновик и архивы").click();
  await click("Архивы переноса");
  await text("Переносов схемы ещё не было.").waitFor();
  await close();
  await click("Выйти");
  await click("Выйти из сессии");
  await b("Войти в аккаунт").waitFor();
};
tests.mobile = async () => {
  for (const width of [320, 390, 768, 911, 1024, 1093, 1280]) {
    await p.setViewportSize({ width, height: 800 });
    await shot("home" + width);
    await noOverflow();
    await click("Настройки просмотра");
    await noOverflow();
    await click("Закрыть настройки");
    await open();
    await noOverflow();
    await shot("studio" + width);
    if (width <= 390)
      assert((await p.locator(".work-heading h1").boundingBox()).y < 640);
    await click(/К расчёту/);
    await p.locator(".form-submit:focus").waitFor();
    assert((await b(/Получить результат/).boundingBox()).y < 800);
    await click(/Импорт/);
    await noOverflow();
    await close();
    await calc();
    await noOverflow();
    await click("График", p.locator(".result-jumps"));
    await p.locator(".sensitivity:focus").waitFor();
    const menu = await p.locator(".result-jumps").boundingBox();
    const section = await p.locator(".sensitivity").boundingBox();
    assert(section.y >= menu.y + menu.height - 1 && section.y < 800);
    if (width === 390) await shot("result-graph390");
    await click("Прогноз ↑");
    await click(/Сравнить сценарий/);
    await age().fill("65");
    await click(/Пересчитать/);
    await b("Сохранить сценарий").waitFor();
    await noOverflow();
    await click(/К результату/);
    await click("История");
    await p.locator(".history-row").first().waitFor();
    await noOverflow();
    await home();
  }
};
tests.imports = async () => {
  await open();
  const upload = async (file) => {
    await p.locator("input[type=file]").setInputFiles(file);
    await label("Лист").waitFor();
  };
  const preview = async () => {
    await click("Проверить выбранную строку");
    await text(/Предпросмотр \/ строка/).waitFor();
  };
  await click(/Импорт/);
  await upload("qa/fixtures/two-rows.csv");
  await label(/Строка данных/).fill("2");
  await preview();
  await label("Точное название признака").fill("HGB Гемоглобин");
  await click(/Добавить сопоставление/);
  await click("Сбросить сопоставления");
  await preview();
  await click("Выбрать кейс для импорта");
  await label("Обезличенный ID нового кейса").fill("CSV");
  await click("Импортировать в новый кейс");
  await dialog().waitFor({ state: "hidden" });
  assert.equal(await age().inputValue(), "35.5");
  await click(/Импорт/);
  await upload(join(tmp, "sample.xlsx"));
  await label("Лист").selectOption("Данные");
  await label(/Строка данных/).fill("2");
  await preview();
  await click("Выбрать кейс для импорта");
  await label(/Заменить показатели текущего/).check();
  await label(/Я подтверждаю замену/).check();
  await click("Заменить показатели");
  await dialog().waitFor({ state: "hidden" });
  assert.equal(await age().inputValue(), "55");
  for (const file of ["profile.json", "profile.txt", "single-column.csv"]) {
    await click(/Импорт/);
    await upload("qa/fixtures/" + file);
    await preview();
    await click("Вставить текст вместо файла");
    await label("Содержимое").fill('{"Возраст":0}');
    await preview();
    await label("Формат вставки").selectOption("text");
    await label("Содержимое").fill("Возраст: 35,5");
    await preview();
    await close();
  }
};

tests.isolation = async () => {
  await open();
  await click("История");
  await label("Найти кейс").fill("предыдущий-кейс");
  await label("С даты").fill("2025-01-01");
  await click("Выйти");
  await text(/потеряете доступ к истории/).waitFor();
  await click("Остаться в студии");
  assert.equal(await label("Найти кейс").inputValue(), "предыдущий-кейс");
  await click("Выйти");
  await click("Выйти из сессии");
  await open();
  await click("История");
  assert.equal(await label("Найти кейс").inputValue(), "");
  assert.equal(await label("С даты").inputValue(), "");
};
tests.fileReset = async () => {
  await open();
  await click(/Импорт/);
  const file = p.locator("input[type=file]");
  await file.setInputFiles("qa/fixtures/profile.json");
  await click(/Вставить текст вместо файла/);
  assert.equal(await file.inputValue(), "");
  await file.setInputFiles("qa/fixtures/profile.json");
  await label("Лист").waitFor();
};
tests.validation = async () => {
  await open();
  await text(/Единица: лет/).first().waitFor();
  await age().fill("-1");
  await click("Проверить профиль");
  await text(/Проверьте значение.*от 0/).first().waitFor();
  await age().fill("oops");
  await label("Найти показатель в полной схеме").fill("zzz");
  await click("Проверить профиль");
  await click(/К первой ошибке/);
  await p.locator(".fields input[aria-invalid=true]:focus").waitFor();
  assert.equal(await age().inputValue(), "oops");
  await click(/С ошибками/);
  await age().fill("25");
  await click(/Все поля/);
  await click(/Пустые/);
  await click(/Заполненные/);
  await click(/Все поля/);
  await click("Убрать поле Возраст");
  const search = label("Найти показатель в полной схеме");
  await search.fill("Возраст");
  await click("Возраст (лет) Добавить +", p.locator(".feature-picker"));
  await age().fill("0");
  await click("Проверить профиль");
  await p.locator(".input-quality").waitFor();
  await label(/Наблюдаемая SOFA/).fill("5");
  assert.equal(await p.locator(".input-quality").count(), 0);
  await calc();
  await text(/Примечания к входным/).click();
  await text("Идентификаторы модели и снимка").click();
  await label("Найти показатель в снимке").fill("возраст");
  await click("Пропуски");
  await click("Со значением");
  await click("Все");
  await b("Методология").last().click();
  await close();
  await click(/Сравнить сценарий/);
  await age().fill("abc");
  await click(/Пересчитать/);
  await p.locator("[aria-invalid=true]").waitFor();
  await click("Сбросить изменения");
  assert.equal(await p.locator("[aria-invalid=true]").count(), 0);
  assert.equal(await p.getByRole("alert").count(), 0);
};
tests.staleSearch = async () => {
  await open();
  await label("Найти показатель в полной схеме").fill("xyzzy");
  await demo(/расширенный/);
  assert.equal(await label("Найти показатель в полной схеме").inputValue(), "");
};
tests.versions = async () => {
  await open();
  if (await b("Сравнить обе").isDisabled()) {
    await text(/модель не установлена|не прошла проверку версии/).waitFor();
    assert(await b("Исходная").isEnabled());
    return;
  }
  for (const cohort of ["sepsis", "peritonitis", "ihd", "il2_postcovid"]) {
    await p.locator(".profile-meta select").selectOption(cohort);
    await click("Сравнить обе");
    const shared = cohort === "sepsis" || cohort === "ihd";
    if (shared) await click("Только общие поля");
    await click(/Синтетический пример/);
    await click(/основной/, dialog());
    await dialog().waitFor({ state: "hidden" });
    assert.equal(await b("Сравнить обе").getAttribute("aria-pressed"), "true");
    if (cohort === "peritonitis") {
      await text("О версиях и качестве моделей").click();
      await p.locator(".version-picker").getByText(/Балл SOFA известен/).waitFor();
      await click(/Добавить недостающие поля модели/);
      await click("Поля экспериментальной 7");
      assert.equal(await p.locator(".fields input").count(), 7);
      await p.locator(".version-picker").screenshot({path:join(out, "picker.png")});
    }
    await calc();
    await text("Экспериментальная минус исходная").waitFor();
    const limits = p.locator(".study-limits");
    await limits.locator("summary").click();
    await limits.getByText(/Даже если обе модели согласны/).waitFor();
    await limits.locator("summary").click();
    assert.equal(await p.locator(".version-pair article").count(), 2);
    const check = p.locator("details.stability");
    assert.equal(await check.locator(".stability-summary").count(), 2);
    await check.getByText(/На общих полях/).waitFor();
    await check.locator("summary").click();
    assert.equal(await check.locator(".stability-model").count(), 2);
    await noOverflow();
    await crop(check, "stability-pair-" + cohort);
    await check.locator("summary").click();
    const why = text("Почему ответы могут отличаться?");
    await why.press("Enter");
    await text(/по-разному учитывают сочетания/).waitFor();
    await why.press("Space");
    const reading = p.locator(".snapshot-summary .reading-guide");
    await reading.locator("summary").click();
    await reading.getByText(/Версии на момент расчёта/).waitFor();
    if (cohort === "ihd") {
      assert.equal(await p.locator(".version-pair .probability-threshold").count(), 2);
      await reading.getByText(/Класс 1 означает «да»/).waitFor();
    } else if (cohort === "il2_postcovid") {
      await reading.getByText(/медицинская расшифровка не подтверждена/).waitFor();
    } else {
      await reading.getByText(/шести систем органов/).waitFor();
    }
    await reading.locator("summary").click();
    await noOverflow();
    const scope = shared ? "Только общие поля" : "Все доступные поля";
    assert.equal(await p.locator(".comparison-scope").innerText(), scope);
    const quality = p.locator(".input-quality");
    assert.equal(await quality.locator("article").count(), 2);
    const help = quality.getByText("Как читать эти числа?");
    await help.press("Enter");
    await quality.getByText(/«Вне диапазона» учитывает/).waitFor();
    await help.press("Space");
    const priorities = quality.getByText("Как выбраны ведущие поля").first();
    await priorities.click();
    assert.equal(await quality.locator("ol li:visible").count(), 5);
    await priorities.click();
    if (await quality.locator(".quality-flags").count()) {
      await quality.locator(".quality-flags summary").first().click();
      assert(await quality.locator(".quality-flags li:visible").count() > 0);
    }
    await crop(quality, cohort + "-input-quality");
    const panel = p.locator(".explain");
    assert.equal(await panel.locator(".effect-list li").count(), 5);
    await crop(panel, cohort + "-explain");
    await click(/Показать все вклады/, panel);
    assert(await panel.locator(".effect-list li").count() > 5);
    await click("Без данных", panel);
    await panel.getByRole("searchbox").fill("zzz");
    assert.equal(await panel.locator(".effect-list li").count(), 0);
    await panel.locator(".explain-head button").last().click();
    assert(await panel.locator(".effect-list li").count() > 0);
    await click("CatBoost", panel);
    const graph = p.locator(".sensitivity");
    await click("Показать график", graph);
    await graph.locator(".sweep-plot").waitFor();
    assert.equal(await graph.locator("polyline").count(), 2);
    const decisions = graph.locator(".point-decision");
    assert.equal(await decisions.count(), ["ihd", "il2_postcovid"].includes(cohort) ? 2 : 0);
    const slider = graph.getByRole("slider");
    const plot = graph.locator(".sweep-plot");
    await plot.scrollIntoViewIfNeeded();
    const box = await plot.boundingBox();
    const y = box.y + box.height / 2;
    const initial = await slider.inputValue();
    await p.mouse.move(box.x + 1, y);
    assert.equal(await slider.inputValue(), initial);
    await p.mouse.down();
    assert.equal(await slider.inputValue(), "0");
    await p.mouse.move(box.x + box.width - 1, y, {steps: 4});
    await p.mouse.up();
    await p.mouse.move(box.x + 1, y);
    assert.equal(await slider.inputValue(), await slider.getAttribute("max"));
    await click("Вернуться к исходной точке", graph);
    assert.equal(await slider.inputValue(), initial);
    await slider.press("End");
    assert.equal(await slider.inputValue(), await slider.getAttribute("max"));
    await graph.locator("summary").click();
    assert(await graph.locator("tbody tr").count() >= 2);
    await graph.locator("summary").click();
    if (cohort === "il2_postcovid") await graph.locator("select").last().selectOption({index:1});
    await crop(graph, cohort + "-graph");
    await graph.getByLabel("От", {exact:true}).fill("abc");
    assert(await b("Обновить график", graph).isDisabled());
    await graph.getByRole("alert").waitFor();
    await click("Сбросить диапазон", graph);
    await graph.getByRole("alert").waitFor({state:"hidden"});
    await b("Скрыть график", graph).waitFor();
    if (cohort === "sepsis") {
      const upper = graph.getByLabel("До", {exact:true});
      assert.equal(await upper.inputValue(), "15");
      await upper.fill("30");
      assert(await b("Обновить график", graph).isDisabled());
      assert.match(await graph.getByRole("alert").innerText(), /максимум 15/);
      await upper.fill("12");
      await graph.getByLabel("От", {exact:true}).fill("5");
      await click("Обновить график", graph);
      await graph.locator(".sweep-axis span").first().filter({hasText:/^5$/}).waitFor();
      await graph.locator("select").first().selectOption({index:1});
      await b("Скрыть график", graph).waitFor();
      assert.equal(await graph.getByRole("alert").count(), 0);
    }
    await p.setViewportSize({width:390,height:844});
    await noOverflow();
    await crop(quality, cohort + "-quality-mobile");
    await crop(graph, cohort + "-graph-mobile");
    await p.setViewportSize({width:1366,height:850});
    await click("Скрыть график", graph);
    await p.locator(".version-answers").screenshot({path:join(out, cohort + "-versions.png")});
    const savedAnswers = await p.locator(".version-pair").innerText();
    await click("История");
    const row = p.locator(".history-row").first();
    await row.getByText(/CatBoost/).waitFor();
    await row.getByRole("button").click();
    await p.locator(".version-pair").waitFor();
    assert.equal(await p.locator(".version-pair").innerText(), savedAnswers);
    if (cohort === "sepsis") {
      await p.reload();
      await text("Экспериментальная минус исходная").waitFor();
      await click(/Сравнить сценарий/);
      await click(/Перейти к полям сценария/);
      await age().fill("65,5");
      await click(/Пересчитать/);
      await click("Сохранить сценарий");
      await click(/Открыть сохранённый/);
      await text("Экспериментальная минус исходная").waitFor();
      await p.locator(".parent-comparison .pair-plot").nth(1).waitFor();
      assert.equal(await p.locator(".comparison-scope").first().innerText(), scope);
    }
    await p.setViewportSize({width:390,height:844});
    await noOverflow();
    await p.setViewportSize({width:1366,height:850});
    await click("Редактировать копию входа");
    await click("Экспериментальная");
    await calc();
    await p.locator(".version-answers").waitFor();
    assert.equal(await p.locator(".version-answers article").count(), 1);
    assert.equal(await p.locator(".input-quality article").count(), 1);
    await click("Сравнить модели на копии");
    await profile().waitFor();
    assert.equal(await b("Сравнить обе").getAttribute("aria-pressed"), "true");
  }
};

tests.guidance = async () => {
  await p.setViewportSize({width: 360, height: 780});
  await open();
  const entry = text("Как вводить значения и пропуски");
  await entry.press("Enter");
  await text(/Ноль считается введённым/).first().waitFor();
  await noOverflow();
  await entry.press("Space");
  const search = label("Найти показатель в полной схеме");
  await search.fill("уровня сознания");
  const glasgow = p.getByRole("textbox", { name: "Шкала Глазго", exact: true });
  assert.equal(await glasgow.inputValue(), "8");
  await noOverflow();
  await shot("field-guide");
  await search.clear();
  await calc();
  await label("Найти показатель в снимке").fill("уровня сознания");
  await p.locator(".input-readout").getByText("Оценка уровня сознания").waitFor();
  await label("Найти показатель в снимке").clear();
  const stability = p.locator("details.stability");
  await stability.locator("summary").tap();
  await stability.getByText(/Проверок с пропуском/).first().waitFor();
  await noOverflow();
  await crop(stability, "stability-mobile");
  await stability.locator("summary").tap();
  const guide = text("Как читать баллы SOFA");
  await guide.waitFor();
  const box = p.locator(".snapshot-summary .reading-guide");
  assert.equal(await box.getAttribute("open"), null);
  await guide.tap();
  await box.getByText(/шести систем органов/).waitFor();
  await crop(box, "sofa-guide");
  await noOverflow();
  await guide.tap();
  await click("Показать график");
  const graph = p.locator(".sensitivity");
  const slider = graph.getByRole("slider");
  await slider.press("End");
  assert.equal(await slider.inputValue(), await slider.getAttribute("max"));
  await graph.getByText(/Δ — разница/).waitFor();
  await noOverflow();
  await b(/Открыть форму сценария/).tap();
  await click(/Перейти к полям сценария/);
  assert.equal(await age().inputValue(), "4.03");
  await age().fill("65,5");
  await b(/Рассчитать и показать прогноз/).tap();
  const result = p.getByRole("heading", {name: "Новый результат"});
  await p.locator(".compare-column").last().getByText("6,01",{exact:true}).waitFor();
  await p.waitForFunction(() => document.activeElement?.textContent === "Новый результат");
  const position = await result.boundingBox();
  assert(position.y >= 0 && position.y < 780);
  await noOverflow();
  await shot("scenario-focus");
  await click("Сохранить сценарий");
  await click(/Открыть сохранённый/);
  await text("Сравнение с исходным анализом").waitFor();
  await p.reload();
  await text("Сравнение с исходным анализом").waitFor();
  await p.locator(".parent-comparison").getByText(/−0,33/).first().waitFor();
  await noOverflow();
};

tests.models = async () => {
  await open();
  for (const cohort of ["sepsis", "ihd", "peritonitis", "il2_postcovid"]) {
    await p.locator(".profile-meta select").selectOption(cohort);
    await p
      .locator(".profile-meta select")
      .getByRole("option", { selected: true })
      .first()
      .waitFor({ state: "attached" });
    for (const which of [/основной/, /расширенный/]) {
      await click(/Синтетический пример/);
      await click(which, dialog());
      await dialog().waitFor({ state: "hidden" });
      assert((await profile().inputValue()).includes(cohort.toUpperCase()));
      const guidance = {
        sepsis: /Масштаб сверен по эритроцитарным индексам/,
        peritonitis: /Коды в легенде и таблице расходятся/,
        ihd: /Безразмерное отношение/,
        il2_postcovid: /Доля от числа лейкоцитов/,
      };
      await p.locator(".field-note").filter({hasText: guidance[cohort]}).first().waitFor();
      const [term, expected] = {
        sepsis: ["коэффициент вариации", "RDW-CV"],
        peritonitis: ["системного воспалительного", "SIRS"],
        ihd: ["липопротеины низкой", "ЛПНП"],
        il2_postcovid: ["естественные киллеры", "NK"],
      }[cohort];
      const search = label("Найти показатель в полной схеме");
      await search.fill(term);
      await p.locator(".fields label, .feature-picker button").filter({hasText: expected}).first().waitFor();
      await noOverflow();
      await search.clear();
      await calc();
      await noOverflow();
      const stage = p.locator(".result-stage");
      const limits = p.locator(".study-limits");
      const toggle = limits.locator("summary");
      assert.equal(await limits.count(), 1);
      assert.equal(await limits.getAttribute("open"), null);
      await toggle.press("Enter");
      await limits.getByText({
        sepsis: /55 записей/, peritonitis: /50 из 696/, ihd: /13 из 101/, il2_postcovid: /Из 59 записей/,
      }[cohort]).waitFor();
      await limits.getByText(/выборки CatBoost неизвестен/).waitFor();
      await crop(limits, "limits-" + cohort);
      await p.setViewportSize({width: 360, height: 780});
      await noOverflow();
      await crop(limits, "limits-mobile-" + cohort);
      await toggle.press("Space");
      assert.equal(await limits.getAttribute("open"), null);
      await p.setViewportSize({width: 1366, height: 768});
      if (cohort === "ihd") {
        await stage.getByText(/Порог для класса 1/).waitFor();
        assert.match(await stage.locator(".class-value").innerText(), /%/);
      } else if (cohort === "il2_postcovid") {
        assert.match(await stage.locator(".class-value").innerText(), /^Группа \d+$/);
        await stage.getByText(/Медицинская расшифровка групп не подтверждена/).waitFor();
      } else {
        await stage.getByText(/прогноз может быть дробным/).waitFor();
      }
      if (cohort === "peritonitis" || cohort === "il2_postcovid") {
        const warning = p.locator(".snapshot-summary .source-review");
        await warning.getByText(/Сверьте с исходными/).waitFor();
        if (cohort === "peritonitis") {
          await warning.locator("summary").click();
          await warning.getByText(/Коды в легенде и таблице различаются/).waitFor();
        } else {
          await warning.getByText(/реагировать на сам пропуск/).waitFor();
        }
        await noOverflow();
      }
      const panel = p.locator("details.stability");
      await panel.locator("summary").press("Enter");
      await panel.getByText(/Проверок с пропуском/).first().waitFor();
      await noOverflow();
      await crop(panel, "stability-" + cohort);
      await panel.locator("summary").press("Space");
      await shot("result-" + cohort);
      await click(/Сравнить сценарий/);
      await p.locator(".scenario-editor").waitFor();
      await toggle.click();
      await limits.getByText(/реакцию модели/).waitFor();
      await toggle.click();
      await p.locator(".scenario-editor .fields input").first().fill("30");
      await click(/Пересчитать/);
      await p.locator("details.stability summary").waitFor();
      await click("Сохранить сценарий");
      await click(/Открыть сохранённый/);
      await click(/Открыть исходный снимок/);
      await click("Редактировать копию входа");
      await profile().waitFor();
    }
  }
};

tests.focus = async () => {
  await open();
  const search = label("Найти показатель в полной схеме");
  await search.fill("возр");
  await waitSaved();
  assert.equal(await search.inputValue(), "возр");
  assert(await search.evaluate((el) => document.activeElement === el));
};
tests.tabs = async () => {
  await open();
  await waitSaved();
  const second = await p.context().newPage();
  await second.goto(p.url());
  await second
    .locator(".case-status")
    .filter({ hasText: "Черновик сохранён" })
    .waitFor();
  await age().fill("37");
  await waitSaved();
  const other = second.getByRole("textbox", { name: "Возраст", exact: true });
  await other.fill("48");
  await second.getByRole("alert").waitFor({ timeout: 5000 });
  assert.equal(await other.inputValue(), "48");
  await second.locator(".draft-tools summary").click();
  // The alert clears on click, before the saved draft reaches the other tab.
  const [response] = await Promise.all([
    second.waitForResponse(
      (r) =>
        r.url().endsWith("/drafts/sepsis") && r.request().method() === "GET",
    ),
    second
      .getByRole("button", { name: "Загрузить сохранённый черновик" })
      .click(),
  ]);
  assert.equal((await response.json()).input.values["Возраст"], "37");
  await second.locator("main[aria-busy=false]").waitFor();
  assert.equal(await second.getByRole("alert").count(), 0);
  assert.equal(await other.inputValue(), "37");
  await second.close();
};
tests.recovery = async () => {
  await open();
  for (const mode of ["dismiss", "retry", "lost"]) {
    await p.route(
      "**/api/v1/analyses",
      async (route) => {
        if (mode === "lost") await route.fetch();
        await route.fulfill({
          status: 503,
          json: {
            code: "simulated",
            message: "Сбой тестовой сети",
            issues: [],
            request_id: "fixture",
          },
        });
      },
      { times: 1 },
    );
    await click(/Получить результат/);
    await click("Скрыть сообщение");
    await click("Проверить результат");
    if (mode === "dismiss") {
      await click(/Завершить попытку/);
      await label(/Я проверил историю/).check();
      await click("Завершить попытку", dialog());
      await dialog().waitFor({ state: "hidden" });
      continue;
    }
    if (mode === "retry") await click("Повторить исходный запрос");
    await b(/Сравнить сценарий/).waitFor();
    await click("Анализ");
  }
  await click("История");
  await p.locator(".history-row").nth(1).waitFor();
  assert.equal(await p.locator(".history-row").count(), 2);
};
tests.pagination = async () => {
  await open();
  await demo(/расширенный/);
  const feature = JSON.parse(readFileSync("artifacts/sepsis/meta.json", "utf8"))
    .features[24];
  await label("Найти показатель в полной схеме").fill(feature);
  await click(feature + " Добавить +", p.locator(".feature-picker"));
  await click("Предыдущая страница показателей");
  await click("Следующая страница показателей");
  await calc();
  await click("Далее");
  await click("Назад");
  await click(/Сравнить сценарий/);
  await p.locator(".scenario-editor .fields input").first().waitFor();
  for (const field of (
    await p.locator(".scenario-editor .fields input").all()
  ).slice(0, 13))
    await field.fill("40");
  await click(/Показать все изменения/);
  await click("Свернуть список");
};

tests.deepLink = async () => {
  await p.goto(url + "/#/history");
  await p
    .locator(".result-actions")
    .getByRole("button", { name: "Войти в аккаунт" })
    .click();
  await close();
  await click(/Открыть локальную сессию/);
  await profile().waitFor();
  await click("История");
  await click(/Открыть студию/);
  await profile().waitFor();
  await p.goto(url + "/#/result/" + "f".repeat(32));
  await p.getByRole("alert").waitFor();
  assert.equal(await text(/Загружаем сохранённый снимок/).count(), 0);
  await click("К истории");
  await click(/Открыть студию/);
  await calc();
  const saved = p.url();
  await p.route(
    "**/api/v1/analyses/*",
    (route) =>
      route.fulfill({
        status: 503,
        json: {
          code: "busy",
          issues: [],
          message: "Проверка",
          request_id: "fixture",
        },
      }),
    { times: 1 },
  );
  await p.reload();
  await click("Повторить загрузку");
  await b(/Сравнить сценарий/).waitFor();
  assert.equal(p.url(), saved);
};
tests.sqlite = async () => {
  await open();
  for (const id of ["QA-RETRY-A", "QA-RETRY-B"]) {
    await profile().fill(id);
    await click(/Получить результат/);
    await text("Ответ вычислен, сохранение ожидает повтора.").waitFor();
    if (id.endsWith("A")) await click(/Повторить сохранение/);
    else {
      await p.reload();
      await click("Проверить результат");
      await click("Повторить сохранение", p.locator(".operation-recovery"));
    }
    await b(/Сравнить сценарий/).waitFor();
    await click("Анализ");
  }
  await click("История");
  await p.locator(".history-row").nth(1).waitFor();
  assert.equal(await p.locator(".history-row").count(), 2);
};
tests.historyRetry = async () => {
  await open();
  await p.route("**/api/v1/analyses?*", route => route.abort(), { times: 1 });
  await click("История");
  await text("Не удалось загрузить историю.").waitFor();
  assert.equal(await p.locator(".history-empty").count(), 0);
  await click("Повторить загрузку");
  await p.locator(".history-empty").waitFor();
  await click(/Открыть студию/, p.locator(".history-empty"));
  await b(/Получить результат/).waitFor();
};
tests.history = async () => {
  const api = p.context().request;
  const base = url + "/api/v1";
  const headers = {
    "x-csrf-token": (await (await api.post(base + "/auth/demo")).json())
      .csrf_token,
  };
  const input = (
    await (await api.get(base + "/examples?cohort=sepsis")).json()
  )[0].input;
  for (let i = 0; i < 21; i++) {
    input.case_id = "QA-" + i;
    const r = await api.post(base + "/cases", {
      headers,
      data: {
        input,
        id: i.toString(16).padStart(32, "0"),
        expected_version: i,
      },
    });
    assert(r.ok(), await r.text());
    const a = await api.post(base + "/analyses", {
      headers: { ...headers, "idempotency-key": "fill-" + i },
      data: input,
    });
    assert(a.ok(), await a.text());
  }
  await p.reload();
  await open();
  await click("Кейсы / переключить");
  await click("Показать ещё");
  await click(/QA-0 /, dialog());
  await dialog().waitFor({ state: "hidden" });
  await click("История");
  await click("Загрузить ещё");
  await p.locator(".history-row").nth(20).waitFor();
  await p.getByRole("combobox", { name: "Направление" }).selectOption("ihd");
  await text(/Записи не найдены/).waitFor();
  await p.getByRole("combobox", { name: "Направление" }).selectOption("sepsis");
  await label("С даты").fill("2024-01-01");
  await label("По дату").fill("2023-12-31");
  await text(/Дата окончания раньше/).waitFor();
  await click("Сбросить фильтры");
  await p.locator(".history-row").first().waitFor();
  assert.equal(await label("С даты").inputValue(), "");
  assert.equal(await label("По дату").inputValue(), "");
  assert.equal(await p.getByRole("combobox", { name: "Направление" }).inputValue(), "");
  await label("С даты").fill("2020-01-01");
  await label("По дату").fill("2099-12-31");
  await label("Найти кейс").fill("qa-20");
  await click(/QA-20/);
  await b(/Сравнить сценарий/).waitFor();
  await p.goBack();
  await text("История исследования.").waitFor();
  await p.goForward();
  await b(/Сравнить сценарий/).waitFor();
};
tests.keyboard = async () => {
  await open();
  await click("Кейсы / переключить");
  await dialog().locator(".case-item").first().waitFor();
  await b("Закрыть панель").focus();
  await p.keyboard.press("Tab");
  assert(
    await dialog()
      .locator("summary")
      .evaluate((e) => e === document.activeElement),
  );
  await p.keyboard.press("Enter");
  await label("Обезличенный ID нового кейса").waitFor();
  await p.keyboard.press("Escape");
  await dialog().waitFor({ state: "hidden" });
  assert(
    await b("Кейсы / переключить").evaluate(
      (e) => e === document.activeElement,
    ),
  );
  await click("Сменить аккаунт");
  await label("Логин").fill("qa_researcher");
  await label("Пароль").fill("incorrect-fixture");
  await click("Войти", dialog());
  await dialog().getByRole("alert").waitFor();
  await close();
  assert.equal(await p.getByRole("alert").count(), 0);
};

tests.offlineExamples = async () => {
  await p.route("**/api/v1/examples?*", (route) =>
    route.fulfill({
      status: 503,
      json: {
        code: "busy",
        issues: [],
        message: "Примеры недоступны",
        request_id: "fixture",
      },
    }),
  );
  await open();
  assert(await b("Примеры").isDisabled());
  assert(await b(/Синтетический пример/).isDisabled());
  await label("Найти показатель в полной схеме").fill("Возраст");
  await click("Возраст (лет) Добавить +");
  await age().fill("33");
  await calc();
  await p.reload();
  await click("История");
  await p.locator(".history-row button").first().click();
  await b(/Сравнить сценарий/).waitFor();
};
tests.scenarioRetry = async () => {
  await open();
  await profile().fill("QA-SCENARIO");
  await calc();
  await click(/Сравнить сценарий/);
  await age().fill("xyz");
  await click(/Пересчитать/);
  await p.locator("[aria-invalid=true]").waitFor();
  await age().fill("41");
  assert.equal(await p.locator("[aria-invalid=true]").count(), 0);
  await click(/Пересчитать/);
  await click("Сохранить сценарий");
  await click(/Повторить сохранение/);
  await click(/Открыть сохранённый/);
  await b(/Открыть исходный/).waitFor();
};
for (const name of only)
  assert(Object.hasOwn(tests, name), "Unknown browser test " + name);
let clicks = 0;
try {
  for (const [name, test] of Object.entries(tests)) {
    if (only.length && !only.includes(name)) continue;
    const context = await browser.newContext({
      viewport: { width: 1366, height: 768 },
      acceptDownloads: true,
      hasTouch: name === "guidance",
    });
    p = await context.newPage();
    p.setDefaultTimeout(8000);
    await p.exposeFunction("countClick", () => clicks++);
    await p.addInitScript(() =>
      document.addEventListener(
        "click",
        (e) => {
          if (e.target.closest?.("button,a,summary")) window.countClick();
        },
        true,
      ),
    );
    p.on("pageerror", (e) => {
      console.error("page error", e.message);
      failures.push(name);
    });
    try {
      await go();
      await test();
      console.log("PASS", name);
    } catch (e) {
      console.error(
        "FAIL",
        name,
        e.message.slice(0, 500),
        e.stack
          .split("\n")
          .filter((l) => l.includes("check.mjs"))
          .slice(0, 2),
      );
      await shot(name + "-failure");
      console.log((await p.locator("body").innerText()).slice(0, 250));
      failures.push(name);
    } finally {
      await context.close();
    }
  }
} finally {
  await browser.close();
}
console.log("Browser actions", clicks, "failures", failures);
if (failures.length) process.exitCode = 1;
