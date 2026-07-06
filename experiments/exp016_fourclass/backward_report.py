#!/usr/bin/env python3
"""Self-contained HTML deep-dive on the BACKWARD originator method — v2 (revised).

v1 built: SHAP, ablation, field stability, multi-agent validation, honest 4-class.
v2 adds the revision: bootstrap CIs everywhere; the buried headline that ONE feature beats the whole
multivariate stack; a fame-contamination audit of the agent labels (they are NOT blind to fame); the era
confound in clique features; and the new clique-timing features (first_mover / wake_lag) that work exactly
where after_density fails. Reads fig/*.png + analysis_*.json + validate.json + probe.json + wake.json."""
import base64
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIG = HERE / "fig"
A = json.loads((HERE / "analysis_earth_vs_popular.json").read_text())
V = json.loads((HERE / "validate.json").read_text())
P = json.loads((HERE / "probe.json").read_text())
W = json.loads((HERE / "wake.json").read_text())
LD = json.loads((HERE / "ladder.json").read_text())
X2 = json.loads((HERE / "axis2.json").read_text())


def img(name):
    return base64.b64encode((FIG / name).read_bytes()).decode()


def ci(trip):
    return f"{trip[0]:.2f} <span class='muted'>[{trip[1]:.2f}–{trip[2]:.2f}]</span>"


CSS = """
body{font-family:-apple-system,Segoe UI,Roboto,Arial,sans-serif;line-height:1.55;color:#1c2230;
max-width:900px;margin:24px auto;padding:0 18px;background:#fcfcfd}
h1{font-size:25px;border-bottom:3px solid #2c3e6b;padding-bottom:6px}
h2{font-size:20px;color:#2c3e6b;margin-top:32px;border-bottom:1px solid #d7dbe6;padding-bottom:4px}
h3{font-size:16px;color:#34406b;margin-top:20px}
p,li{font-size:15px}
code{background:#eef0f5;padding:1px 5px;border-radius:4px;font-size:13px}
figure{margin:14px 0;text-align:center}
img{max-width:100%;border:1px solid #e2e6ef;border-radius:8px}
figcaption{font-size:13px;color:#5b6680;margin-top:5px;text-align:left}
table{border-collapse:collapse;width:100%;font-size:13.5px;margin:10px 0}
th,td{padding:5px 9px;border-bottom:1px solid #e7eaf1;text-align:left}
th{color:#2c3e6b}
.key{background:#fff8e6;border:1px solid #e8d48a;border-radius:8px;padding:11px 14px;margin:12px 0}
.rev{background:#eef6ee;border:1px solid #b9d8b9;border-radius:8px;padding:11px 14px;margin:12px 0}
.good{color:#1d7a44;font-weight:600}.bad{color:#c0392b;font-weight:600}.muted{color:#777}
.tag{font-size:11px;padding:1px 7px;border-radius:9px;color:#fff;background:#2c7a4b;font-weight:600}
"""

mc = P["models_ci"]
fame = P["fame_word_share_in_originator_reasons"]
yb = P["year_buckets_open_corpus"]
ea = P["expert_vs_agent_gold"]
hiW = W["agent: hi-impact\n(corpus-only)"]
goldW = W["gold: earth vs popular"]
ngW = W["agent: открытый корпус"]

four_rows = "".join(
    f"<tr><td><b>{r['cls']}</b></td><td>{r['P']:.2f}</td><td>{r['R']:.2f}</td>"
    f"<td>{r['F1']:.2f}</td><td>{r['n']}</td></tr>" for r in V["honest_4class"])
gap_rows = "".join(
    f"<tr><td>{g['regime']}</td><td><b>{g['auc']:.2f}</b></td><td>{g['n']}</td></tr>" for g in V["gap"])
new_orig = "".join(
    f"<li><b>{n['title']}</b> <span class='muted'>(orig {n['o']:.2f}, cit {n['i']:.2f}, метод→{n['quad']})</span></li>"
    for n in V["new_originators"][:12])
yb_rows = "".join(
    f"<tr><td>{r['bucket']}</td><td>{r['n']}</td><td>{r['orig_rate']:.0%}</td>"
    f"<td><b>{r['auc_cit'] if r['auc_cit'] is not None else '—'}</b></td>"
    f"<td>{r['auc_geom'] if r['auc_geom'] is not None else '—'}</td></tr>" for r in yb)

HTML = f"""<!DOCTYPE html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BACKWARD v2 — глубокий разбор оригинатор-метода</title><style>{CSS}</style></head><body>

<h1>🧭 BACKWARD v2: что на самом деле ловит citation-free «оригинатор»</h1>
<p>Глубокая интерпретация обратного метода: <b>SHAP</b>, <b>абляция</b>, <b>стабильность</b>, независимая
<b>мульти-агентная проверка</b> (60 LLM-агентов) — плюс <span class="tag">ревизия v2</span>: доверительные
интервалы, аудит самих агентских меток и два новых признака. v2 меняет часть выводов v1 — все правки
помечены.</p>

<div class="key">📌 <b>Итог тремя пунктами.</b><br>
<b>(1) Сигнал реален, но это ОДИН признак.</b> <code>after_density</code> в одиночку отличает землетрясения
от популярно-производных на экспертном gold: AUC {ci(mc['single_after_density'])}. Вся 9-признаковая модель —
<b class="bad">хуже</b>: {ci(mc['full9_loyo'])}; P(один&nbsp;признак&nbsp;лучше)&nbsp;=&nbsp;<b>{mc['p_single_beats_full9']:.0%}</b>.<br>
<b>(2) «Провал на открытом корпусе» — наполовину проблема МЕТОК.</b> Агенты не слепы к славе: {fame:.0%}
их обоснований «оригинатор» прямо ссылаются на влияние/известность, и в знакомой им эре (≤2023) их вердикт
предсказывается <i>цитированиями</i> с AUC 0.82. На статьях после их knowledge cutoff — уже нет (~0.5).<br>
<b>(3) Никакие фичи не «докидывают» — но бленд двух wake-измерений чуть улучшает ось.</b> Жадный отбор
(LOYO): любое добавление к <code>after_density</code> модель только ухудшает. Однако эра-нормированный
<code>wake_lag</code> — честный №2 (одиночный AUC 0.69), и параметр-фри ось
<b>v2&nbsp;=&nbsp;mean(after_density,&nbsp;wake_lag)</b> даёт {X2['gold']['v2']:.3f}
[{X2['gold']['v2_ci'][0]:.2f}–{X2['gold']['v2_ci'][1]:.2f}] против {X2['gold']['ad']:.3f}
(лучше в {X2['gold']['p_v2_beats_ad']:.0%} бутстрепов — стабильный небольшой плюс, не статзначимый).</div>

<h2>1. Что движет разделением — SHAP</h2>
<p>Модель (lightgbm) обучена отличать EARTH-QUAKER (1) от POPULAR-DERIVATIVE (0) среди {A['n']} экспертных
статей по {len(A['shap_mean_abs'])} геометрическим признакам:</p>
<figure><img src="data:image/png;base64,{img('shap_beeswarm_earth_vs_popular.png')}">
<figcaption><b>SHAP beeswarm.</b> Главный двигатель — <code>after_density</code> (высокие значения толкают
к «оригинатору»). Остальные признаки — заметно слабее.</figcaption></figure>
<figure><img src="data:image/png;base64,{img('shap_bar_earth_vs_popular.png')}">
<figcaption>Средний |вклад| по признакам.</figcaption></figure>
<div class="key">⚠️ <b>Урок: SHAP ≠ польза.</b> У <code>lead_years</code> высокий SHAP
({A['shap_mean_abs'].get('lead_pct',0):.2f}), но в одиночку он на уровне случайности (AUC
{A['single_auc'].get('lead_pct',0):.2f}) и его удаление модель <i>не ухудшает</i> — lightgbm на 142 точках
использует его для переобучения. SHAP описывает <i>обученную модель</i>, честную пользу показывает
абляция.</div>

<h2>2. <span class="tag">v2</span> Проще — лучше: один признак бьёт всю модель</h2>
<div class="rev"><b>Правка v1.</b> В первой версии в заголовке абляции стояло «full AUC 0.648», и это
читалось как качество метода. На самом деле 0.648 — это качество <i>перегруженной</i> модели:
<b>один признак без всякого обучения даёт 0.759</b>. При n=142 добавление 8 признаков стабильно ВРЕДИТ
(LOYO). Честная модель метода — одна перцентиль <code>after_density</code>.</div>
<figure><img src="data:image/png;base64,{img('ci_models.png')}">
<figcaption>Bootstrap 95% CI. Один признак: {ci(mc['single_after_density'])}; PURE-4 (LOYO):
{ci(mc['pure4_loyo'])}; все 9 (LOYO): {ci(mc['full9_loyo'])}. Парный bootstrap: единственный признак лучше
полной модели в {mc['p_single_beats_full9']:.0%} ресемплов.</figcaption></figure>
<figure><img src="data:image/png;base64,{img('dist_gold.png')}">
<figcaption>Как выглядит AUC 0.76 глазами: распределения <code>after_density</code> пересекаются —
разделение частичное, никакой магии. Порог 0.77 (точка Юдена) отмечен пунктиром.</figcaption></figure>
<h3>Какие фичи вообще что-то «докидывают»? Жадная лестница</h3>
<p>Прямой ответ на вопрос «топ 2-5 фич»: <b>стартуем с лучшего одиночного признака и жадно добавляем</b>
(каждый шаг — честный LOYO). Топ-5 одиночных на gold:
{", ".join(f"<code>{k.replace('r_','')}</code> {v:.2f}" for k, v in sorted(LD['gold_earth_vs_popular']['singles'].items(), key=lambda kv: -kv[1])[:5])}.</p>
<figure><img src="data:image/png;base64,{img('feature_ladder.png')}">
<figcaption><b>Лестница плоская или падает в обоих режимах</b> — ни одна добавка не улучшает LOYO-модель
поверх лучшего одиночного признака. Честный ответ: «фич, которые докидывают» в обучаемой модели —
<b>нет</b>; сильные соседи (<code>wake_lag</code> 0.69, <code>frac_after</code> 0.67,
<code>first_mover</code> 0.65) — коррелированные <i>заменители</i>, не дополнения. Единственное исключение —
параметр-фри бленд, см. §8.</figcaption></figure>

<h2>3. Абляция — что важно «по-честному» (LOYO)</h2>
<figure><img src="data:image/png;base64,{img('ablation_earth_vs_popular.png')}">
<figcaption>Падение out-of-fold AUC при удалении признака. Несущий — <code>after_density</code> (−0.07 при
удалении). <b>Обратите внимание на отрицательные столбики</b>: удаление <code>frac_after</code> и
<code>prior_nov</code> модель <i>улучшает</i> — ещё одно свидетельство, что мультивариативная модель на
этом n перегружена.</figcaption></figure>

<h2>4. Стабильность по областям</h2>
<figure><img src="data:image/png;base64,{img('stability_field_earth_vs_popular.png')}">
<figcaption>AUC <code>after_density</code> по областям: {", ".join(f"{s['field']} {s['auc']:.2f}" for s in A['stability_field'])}.
Держится в CL/CV/LG; cs.AI — n=12, не вывод.</figcaption></figure>

<h2>5. Независимая мульти-агентная проверка</h2>
<p>275 статей, стратифицированных по квадрантам (оригинаторность × влияние) + срез gold; каждую судили
<b>3 независимых LLM-агента</b> (60 агентов, 95% единогласия): «оригинатор или производное?» — вслепую к
нашим признакам и оценкам.</p>
<figure><img src="data:image/png;base64,{img('validate_gap.png')}">
<figcaption><b>Разрыв обобщения.</b>
<table><tr><th>режим</th><th>AUC after_density→оригинатор</th><th>n</th></tr>{gap_rows}</table>
<span class="tag">v2</span> Интерпретацию низа таблицы см. §6: на открытом корпусе ненадёжен не только
метод, но и сами метки.</figcaption></figure>
<figure><img src="data:image/png;base64,{img('validate_quadrant.png')}">
<figcaption>Доля agent-оригинаторов по ячейкам метода: даже лучшая (EARTH) — {[q['pct'] for q in V['quadrant_orig_rate'] if q['cell']=='EARTH'][0]:.0f}%,
FORGOTTEN — {[q['pct'] for q in V['quadrant_orig_rate'] if q['cell']=='FORGOTTEN'][0]:.0f}%.</figcaption></figure>

<h2>6. <span class="tag">v2</span> Аудит самих меток: агенты не слепы к славе</h2>
<div class="rev"><b>Правка v1.</b> v1 трактовал «AUC 0.41 на открытом корпусе» как чистый провал метода.
Ревизия показывает: <b>метки тоже загрязнены</b>. Агенты «вслепую» судили текст, но у них в весах —
вся история цитирования знакомых статей (PPO они узнают в лицо). Значит, на знакомой эре их «оригинатор»
частично = «знаменитая статья», и провал метода на таких метках нельзя отделить от провала меток.</div>
<ul>
<li><b>Текстовая улика:</b> {fame:.0%} обоснований вердикта «оригинатор» содержат слова
«influential / widely adopted / foundational…» — то есть память о <i>последствиях</i>, а не только текст.</li>
<li><b>Статистическая улика:</b> на открытом корпусе вердикт агентов предсказывается цитированиями
(AUC {ci(P['agent_label_predictors_open_corpus']['citations (fame)'])}) лучше, чем любой геометрией.</li>
<li><b>Хронологическая улика:</b>
<table><tr><th>эра</th><th>n</th><th>доля «оригинатор»</th><th>cit → вердикт (AUC)</th><th>after_density → вердикт</th></tr>{yb_rows}</table>
В знакомой эре слава предсказывает вердикт (0.82); после knowledge cutoff — уже случайность. Пост-cutoff
срез — единственные по-настоящему «текстовые» метки, но их мало (n={yb[-1]['n']}, позитивов ~{max(1,int(yb[-1]['n']*yb[-1]['orig_rate']))}) — не хватает для вердикта.</li>
<li><b>Градиент согласия с экспертами</b> (gold-срез): earth-quakers (знамениты) — {ea['earth']['agent_originator_rate']:.0%} согласие;
популярные инструменты — {1-ea['popular']['agent_originator_rate']:.0%} согласие с «derivative»; а вот
<b>UNDERRATED (прозорливые, но малоизвестные) агенты признают лишь в {ea['underrated']['agent_originator_rate']:.0%}</b> случаев —
именно там, где славы нет, судьи расходятся.</li>
</ul>
<div class="key">🕯️ <b>Структурный вывод про FORGOTTEN-PIONEER.</b> Забытого пионера <i>по определению</i>
нельзя подтвердить судьёй, который опирается на память о влиянии, — у забытых статей влияния нет. Ни люди,
ни LLM «задним числом» это не решают: подтверждение приходит только когда идею переизобретают
(Komatsuzaki→RETRO). Поэтому precision ячейки FORGOTTEN — <b>структурно неизмерим сверху</b>; честная
роль этой ячейки — генератор кандидатов для ручной проверки.</div>

<h2>7. Честная метрика 4 классов (без «by construction»)</h2>
<p>«Истина» = agent-оригинатор × влияние (независимая разметка, не наша конструкция):</p>
<table><tr><th>класс</th><th>Prec</th><th>Recall</th><th>F1</th><th>n</th></tr>{four_rows}</table>
<p>ORDINARY precision <b class="good">{[r['P'] for r in V['honest_4class'] if r['cls']=='ordinary'][0]:.2f}</b> —
теперь реальное измерение (было 1.00 тавтологией). <span class="tag">v2</span> Оговорка: числа для EARTH и
особенно FORGOTTEN <b>занижены слава-смещением меток</b> (§6) — считать их нижними границами.</p>

<h2>8. <span class="tag">v2</span> Новый угол: не «плотность волны», а «кто пришёл в клику первым»</h2>
<p>Гипотеза после аудита: <code>after_density</code> ловит «плотную горячую окрестность» — а основателя
должно выдавать <b>время</b>: он приходит <i>раньше своей клики</i>. Для каждой статьи взяли топ-50
семантических соседей по всему корпусу (442K) и посчитали: <code>first_mover</code> — доля клики,
опубликованная ПОСЛЕ неё; <code>wake_lag</code> — на сколько лет медиана клики позже неё;
<code>excess_wake</code> — своя <code>after_density</code> минус средняя по клике.</p>
<figure><img src="data:image/png;base64,{img('wake_fix.png')}">
<figcaption>Три режима, 95% CI. На gold (экспертные метки) выигрывает raw <code>after_density</code>
({ci(goldW['after_density (raw)'][:3])}), клика-тайминг у нуля. На hi-impact корпусе (слава
контролирована, agent-метки) — наоборот: <code>first_mover</code> {ci(hiW['first_mover'][:3])} и
<code>wake_lag</code> {ci(hiW['wake_lag'][:3])} против raw {ci(hiW['after_density (raw)'][:3])}
(ниже случайности!).</figcaption></figure>
<div class="rev"><b>Пойманный конфаунд (важно для честности).</b> В первом прогоне first_mover на gold
показывал 0.46 «против» — оказалось, это <b>эра-артефакт</b>: gold-землетрясения в медиане 2020 года,
популярные — 2018-го, а у более старых статей механически больше «после». В эра-согласованных срезах
first_mover на gold ≈ 0.53 (шум), не анти-сигнал. (Сам <code>after_density</code> от этого конфаунда
защищён — он within-year перцентиль.)</div>
<h3>После нормировки по году: что выжило</h3>
<p>Пересчитали клика-фичи как <b>within-year перцентили против случайного референса</b> (400 статей/год).
Итог двусторонний: (а) на gold клика-фичи «ожили» — <code>wake_lag</code> из инвертированного 0.36 стал
честным <b>№2 одиночным признаком (0.69)</b>, <code>first_mover</code> 0.65; (б) но на корпусе сырой
выигрыш first_mover (0.66) <b>тоже оказался эра-артефактом</b> — после нормировки 0.54: агенты
(слава-смещённые) чаще зовут «оригинаторами» старые статьи, а у старых статей механически высокий сырой
first_mover. Двойной урок про один и тот же конфаунд с двух сторон.</p>
<h3>Ось оригинатора v2 — что реально улучшает метод</h3>
<p>Жадная логистика ничего не добавила (§2), но <b>параметр-фри бленд</b> двух независимых измерений
кильватера — плотности (<code>after_density</code>) и времени (<code>wake_lag</code>) — улучшает ось:</p>
<figure><img src="data:image/png;base64,{img('axis2_gold.png')}">
<figcaption><b>v2 = mean(after_density, wake_lag)</b>: gold AUC {X2['gold']['v2']:.3f}
[{X2['gold']['v2_ci'][0]:.2f}–{X2['gold']['v2_ci'][1]:.2f}] против {X2['gold']['ad']:.3f} у v1;
лучше в {X2['gold']['p_v2_beats_ad']:.0%} бутстрепов. По областям:
{", ".join(f"{f['field']} {f['ad']:.2f}→{f['v2']:.2f}" for f in X2['fields'])} — направленно лучше везде,
где хватает n (cs.AI n=12 — шум). Не статзначимо на n=142, но бесплатно (ноль параметров) и робастнее:
два разных способа измерить один кильватер.</figcaption></figure>
<p><b>4-класс с осью v2</b> (истина = agent-метки, порог Юдена v2 = {X2['gold']['youden_thr_v2']:.2f}):
ORDINARY F1 <b class="good">{[r['F1'] for r in X2['four_before'] if r['cls']=='ordinary'][0]:.2f} →
{[r['F1'] for r in X2['four_after'] if r['cls']=='ordinary'][0]:.2f}</b> (recall 0.49→0.78 — v2 гораздо
реже ложно зовёт рядовые статьи «оригинаторами»); EARTH {[r['F1'] for r in X2['four_before'] if r['cls']=='EARTH'][0]:.2f}→{[r['F1'] for r in X2['four_after'] if r['cls']=='EARTH'][0]:.2f} —
проседает, но именно на слава-заражённых метках (§6), где «пропущенные» v2 старые знаменитости — спорная
истина. На доверенных метках (gold) v2 строго не хуже. Вердикт: <b>v2 — новая ось по умолчанию</b> для
оригинатора; выигрыш скромный, но согласованный.</p>

<h2>9. Бонус: новые оригинаторы, найденные агентами</h2>
<p>{len(V['new_originators'])} единогласных agent-оригинаторов вне исходного gold — кандидаты в золотой набор:</p>
<ul>{new_orig}</ul>

<h2>10. Честный вывод (v2)</h2>
<ul>
<li><b>Ядро подтверждено и упрощено:</b> один citation-free признак <code>after_density</code> отличает
экспертные землетрясения от популярно-производных: AUC {ci(mc['single_after_density'])}; агенты согласны с
экспертами на этом срезе (0.80). Мультивариативная надстройка только вредит.</li>
<li><b>Граница уточнена:</b> на открытом корпусе метод сигнала не показывает, но и метки там ненадёжны
(слава-загрязнение §6). Что из этого доминирует — <i>открытый вопрос</i>; решается пост-cutoff разметкой,
а не спорами.</li>
<li><b>FORGOTTEN-PIONEER — эпистемологически особый класс:</b> его нельзя валидировать ретроспективным
судьёй в принципе; только генератор кандидатов + подтверждение через переизобретение.</li>
<li><b>Улучшение метода — ось v2</b> = mean(<code>after_density</code>, <code>wake_lag</code>): gold
{X2['gold']['ad']:.2f}→{X2['gold']['v2']:.2f}, направленно лучше во всех измеримых областях, ноль
параметров. В обучаемой модели ни одна фича не «докидывает» (жадная лестница плоская) — улучшение достижимо
только блендом независимых измерений одного конструкта.</li>
<li><b>Методологический урок × 2:</b> один и тот же эра-конфаунд чуть не породил и ложный минус (клика-фичи
«инвертированы» на gold), и ложный плюс (сырой first_mover «работает» на корпусе). Любой признак с временнóй
асимметрией — только within-year перцентилем.</li>
</ul>
</body></html>"""

(HERE / "backward_report.html").write_text(HTML)
print(f"wrote backward_report.html ({len(HTML)//1024} KB)")
