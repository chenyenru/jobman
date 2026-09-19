"""Dependency-free, task-first control board. All remote text uses textContent."""

DASHBOARD = r'''<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <meta name="color-scheme" content="light">
  <title>Calibarn · TPU Control</title>
  <style>
    :root { font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; color:#263342; background:#f5f6fa; --muted:#637084; --line:#e2e6ee; --green:#17776b; --purple:#7953b0; }
    * { box-sizing:border-box; }
    body { margin:0; }
    button,input,select,summary { font:inherit; }
    button,summary { cursor:pointer; }
    button { color:inherit; }
    button:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible,a:focus-visible { outline:3px solid #a994dd; outline-offset:3px; }
    button:disabled { cursor:wait; opacity:.65; }
    .shell { max-width:1260px; margin:0 auto; padding:0 40px; }
    .masthead { height:84px; display:flex; align-items:center; justify-content:space-between; border-bottom:1px solid var(--line); gap:20px; }
    .brand { display:flex; align-items:center; gap:12px; font-weight:750; font-size:18px; letter-spacing:-.5px; }
    .brand-mark { display:grid; grid-template-columns:repeat(2,7px); gap:3px; padding:10px; background:#273143; border-radius:10px; }
    .brand-mark i { width:7px; height:7px; border-radius:2px; background:#f3f5fc; }
    .brand-mark i:last-child { background:#7cdecd; }
    .project { border-left:1px solid #e2e6ee; padding-left:16px; margin-left:4px; font-size:12px; color:var(--muted); font-weight:500; letter-spacing:0; }
    .connection { display:flex; align-items:center; gap:8px; font-size:12px; color:var(--muted); }
    .connection-dot { height:7px; width:7px; border-radius:50%; background:#87978c; flex-shrink:0; }
    .connection.is-connected .connection-dot { background:#4a8b62; }
    .connection.is-disconnected .connection-dot { background:#a77936; }
    main { padding-bottom:52px; }
    .page-heading { display:flex; justify-content:space-between; align-items:flex-end; gap:20px; padding:36px 0 25px; }
    .eyebrow { font-size:10px; text-transform:uppercase; font-weight:750; letter-spacing:1.7px; color:var(--muted); margin:0 0 8px; }
    h1 { font-size:34px; line-height:1.15; letter-spacing:-1.2px; font-weight:650; margin:0 0 10px; }
    .subtitle { margin:0; color:var(--muted); max-width:620px; font-size:13px; }
    .button { border:1px solid #dce1eb; background:#fff; border-radius:8px; padding:8px 13px; font-size:12px; font-weight:600; white-space:nowrap; }
    .button:hover { background:#f0eef8; }
    .summary-strip { display:flex; flex-wrap:wrap; gap:7px 24px; margin:0 0 21px; font-size:12px; color:var(--muted); }
    .summary-strip strong { color:#304055; margin-right:5px; font-size:14px; }
    .banner { margin-bottom:20px; border:1px solid #e6d6b5; background:#fff9ee; color:#785d2c; border-radius:10px; padding:12px 15px; font-size:12px; }
    [hidden] { display:none !important; }
    .task-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px; }
    .task-card { background:#fff; border:1px solid var(--line); border-radius:14px; min-width:0; box-shadow:0 3px 5px #24392b02; overflow:hidden; display:flex; flex-direction:column; }
    .task-main { padding:24px 25px 20px; flex:1; }
    .task-top { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; margin-bottom:16px; }
    .kind { display:flex; align-items:center; gap:7px; font-size:10px; font-weight:750; text-transform:uppercase; letter-spacing:1.2px; color:var(--muted); }
    .kind-icon { display:grid; place-items:center; border:1px solid #dfe6ed; border-radius:5px; width:21px; height:21px; font-size:12px; letter-spacing:0; color:#248778; }
    .kind.training .kind-icon { color:var(--purple); border-color:#e7ddf3; }
    .badge { display:inline-flex; align-items:center; gap:6px; border-radius:6px; background:#eff2ed; color:#637084; padding:4px 8px; font-size:10px; font-weight:700; line-height:1.35; max-width:100%; letter-spacing:.1px; }
    .badge:before { content:""; width:5px; height:5px; flex-shrink:0; border-radius:50%; background:currentColor; }
    .badge.progressing { color:#17776b; background:#e7f6f1; }
    .badge.active { color:#296c86; background:#eaf4fa; }
    .badge.waiting { color:#88651d; background:#fff6df; }
    .badge.completed { color:#7953b0; background:#f1ecfc; }
    .badge.unverified { color:#816222; background:#fff5e4; }
    .task-title { font-size:20px; line-height:1.35; letter-spacing:-.55px; font-weight:650; margin:0 0 7px; overflow-wrap:anywhere; }
    .task-description { color:var(--muted); font-size:12px; margin:0 0 22px; min-height:18px; }
    .progress-head { display:flex; justify-content:space-between; align-items:baseline; gap:12px; margin-bottom:9px; }
    .counter { display:flex; align-items:baseline; gap:6px; min-width:0; }
    .counter strong { font-variant-numeric:tabular-nums; font-size:28px; font-weight:600; letter-spacing:-.9px; color:#26364a; }
    .counter span { font-size:12px; color:var(--muted); }
    .percentage { font-size:11px; font-variant-numeric:tabular-nums; color:var(--muted); }
    .progress-track { height:5px; background:#eef0f6; overflow:hidden; border-radius:4px; }
    .progress-fill { display:block; height:100%; background:#3a9c91; border-radius:4px; }
    .training .progress-fill { background:#aa88cf; }
    .task-card.unverified .progress-fill { background:#adb6c5; }
    .progress-caption { display:flex; flex-wrap:wrap; justify-content:space-between; gap:4px 14px; margin:8px 0 6px; font-size:10px; color:var(--muted); }
    .progress-measured { font-size:10px; color:#718097; margin-bottom:18px; font-variant-numeric:tabular-nums; }
    .progress-measured.stale,.progress-measured.unknown { color:#8b6c32; }
    .progress-block.stale .progress-fill,.progress-block.unknown .progress-fill { background:#adb6c5; }
    .evidence { border-top:1px solid #edf0f6; padding-top:14px; min-height:67px; }
    .evidence-label { font-size:10px; color:#67758d; text-transform:uppercase; letter-spacing:.8px; font-weight:650; margin:0 0 5px; }
    .evidence p:last-child { color:#5c6d85; font-size:12px; margin:0; line-height:1.6; overflow-wrap:anywhere; }
    .placement { display:flex; align-items:flex-start; gap:7px; color:#5c6d85; font-size:11px; margin-top:13px; }
    .placement:before { content:"›"; color:#8997ad; }
    .placement .mono { overflow-wrap:anywhere; font-size:10px; }
    .mono { font-family:ui-monospace,SFMono-Regular,Consolas,monospace; }
    .observed { color:#758299; font-size:10px; margin-top:10px; font-variant-numeric:tabular-nums; }
    .replicas { border-top:1px solid var(--line); background:#fafbfe; }
    .replicas > summary { padding:12px 25px; color:#626e85; font-size:11px; list-style:none; display:flex; justify-content:space-between; align-items:center; gap:12px; }
    .replicas > summary::-webkit-details-marker { display:none; }
    .replicas > summary:after { content:"+"; font-size:17px; font-weight:400; }
    .replicas[open] > summary:after { content:"−"; }
    .replica-list { padding:0 25px 14px; }
    .shard-row { padding:13px 0; border-top:1px solid #e8ecf4; }
    .shard-top { display:flex; justify-content:space-between; gap:10px; align-items:center; margin-bottom:6px; }
    .shard-name { font-size:11px; font-weight:600; overflow-wrap:anywhere; }
    .shard-progress { font-size:12px; margin:5px 0; }
    .shard-meta { font-size:10px; color:var(--muted); overflow-wrap:anywhere; }
    .empty { padding:35px 20px; text-align:center; color:var(--muted); font-size:13px; }
    .infrastructure { border:1px solid var(--line); border-radius:12px; margin-top:28px; background:#fff; overflow:hidden; }
    .infrastructure > summary { list-style:none; padding:20px 23px; display:flex; justify-content:space-between; align-items:center; gap:12px; }
    .infrastructure > summary::-webkit-details-marker { display:none; }
    .infrastructure-heading { font-size:14px; font-weight:650; letter-spacing:-.2px; }
    .infrastructure-description { display:block; margin-top:3px; font-size:11px; color:var(--muted); font-weight:400; }
    .infra-count { font-size:11px; color:var(--muted); text-align:right; }
    .infra-count:after { content:" +"; font-size:17px; padding-left:10px; }
    .infrastructure[open] .infra-count:after { content:" −"; }
    .infra-body { border-top:1px solid var(--line); padding:0 23px 20px; }
    .infra-tools { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:15px; padding:17px 0; }
    .tabs { display:flex; gap:4px; border-radius:8px; padding:3px; background:#f0f1f7; }
    .tab { border:0; background:transparent; padding:7px 12px; border-radius:6px; font-size:11px; color:var(--muted); }
    .tab[aria-selected="true"] { background:#fff; box-shadow:0 1px 3px #24392b10; color:#31425b; font-weight:650; }
    .search { display:flex; align-items:center; gap:8px; font-size:11px; color:var(--muted); }
    .search input { width:220px; border:1px solid #dce2ed; background:#fff; border-radius:7px; padding:7px 10px; color:#304055; font-size:12px; }
    .experiment-filters { display:flex; flex-wrap:wrap; align-items:center; gap:12px; margin-bottom:20px; }
    .experiment-filters label { display:flex; align-items:center; gap:8px; font-size:12px; color:var(--muted); }
    .experiment-filters input,.experiment-filters select { min-width:0; border:1px solid #dce2ed; background:#fff; border-radius:7px; padding:8px; color:#304055; }
    .filter-count { font-size:12px; color:var(--muted); }
    .experiment-resources { border-top:1px solid var(--line); padding-top:16px; margin-top:16px; }
    .experiment-resources h3 { margin:0 0 10px; font-size:12px; }
    .experiment-resource-list { max-height:340px; overflow:auto; display:grid; gap:10px; }
    .experiment-resource { padding:12px; border:1px solid var(--line); border-radius:8px; font-size:11px; overflow-wrap:anywhere; }
    .experiment-resource .mono { display:block; margin-bottom:5px; }
    .resource-status { display:flex; flex-wrap:wrap; gap:6px 14px; margin:6px 0; }
    .table-wrap { overflow:auto; border:1px solid #e5e9f1; border-radius:8px; max-height:480px; }
    table { width:100%; border-collapse:collapse; font-size:11px; }
    th { background:#f8f9fc; font-size:9px; text-transform:uppercase; letter-spacing:.8px; color:#6a7990; font-weight:650; text-align:left; position:sticky; top:0; z-index:1; }
    th,td { padding:11px 12px; border-bottom:1px solid #edf0f6; vertical-align:top; }
    td { color:#566781; max-width:350px; overflow-wrap:anywhere; }
    tr:last-child td { border-bottom:0; }
    .table-note { color:var(--muted); font-size:10px; margin:12px 0 0; }
    .pagination { display:flex; align-items:center; justify-content:space-between; gap:15px; margin-top:12px; font-size:11px; color:var(--muted); }
    footer { display:flex; justify-content:space-between; gap:15px; flex-wrap:wrap; padding-top:20px; color:#738199; font-size:10px; }
    body.disconnected .task-card { background:#f7f8fc; }
    body.disconnected .task-main { opacity:.75; }
    body.disconnected .progress-fill { background:#aab4c5; }
    body.disconnected .badge { color:#816222; background:#faf1df; }
    @media (max-width:760px) {
      .shell { padding:0 20px; } .masthead { height:72px; } .project { display:none; }
      .page-heading { padding-top:27px; } h1 { font-size:29px; }
      .task-grid { grid-template-columns:1fr; } .task-main { padding:22px; }
      .replicas > summary { padding:12px 22px; } .replica-list { padding:0 22px 12px; }
      .subtitle { max-width:410px; } .summary-strip { gap:7px 17px; }
      .infra-body { padding:0 15px 15px; } .infrastructure > summary { padding:17px; }
      .infra-tools { align-items:stretch; } .search { width:100%; } .search input { width:100%; }
    }
    .assignment-tools { display:flex; flex-wrap:wrap; gap:12px; align-items:end; margin:16px 0; }
    .assignment-tools label { display:flex; flex-direction:column; gap:5px; }
    .assignment-tools input,.assignment-tools select,.assignment-select { padding:8px; border:1px solid #ccc; border-radius:5px; background:white; color:#304055; max-width:360px; }
    .assignment-preview { padding:16px; margin:12px 0; border:1px solid #c6b7e3; border-radius:8px; }
    .assignment-error { color:#ac3d53; white-space:pre-wrap; }
    .assignment-check { width:18px; height:18px; }
    @media (prefers-reduced-motion:no-preference) { .progress-fill { transition:width .3s ease; } }

    :root { --ruby:#a83d57; --violet:#7953b0; --teal:#17776b; --ink:#263342; }
    body { background:radial-gradient(ellipse at 88% 0%,#e9e4f633,transparent 42%),#f5f6fa; }
    .shell { max-width:1500px; padding:0 42px; }
    .masthead { height:84px; border-bottom:0; }
    .brand { letter-spacing:-.4px; gap:12px; }
    .brand-mark { background:#273143; box-shadow:inset 0 0 0 1px #ffffff28; border-radius:9px; transform:rotate(-5deg); }
    .brand-mark i:nth-child(2) { background:#d4b6ef; } .brand-mark i:nth-child(3) { background:#f1c38e; }
    .project { text-transform:uppercase; letter-spacing:1.3px; font-size:10px; }
    .nav { display:flex; gap:6px; align-items:center; border-bottom:1px solid var(--line); padding-bottom:15px; }
    .nav-button { display:flex; align-items:center; gap:10px; background:none; border:0; padding:10px 16px; border-radius:8px; font-size:12px; color:var(--muted); font-weight:600; }
    .nav-button:hover { background:#ebeef5; } .nav-button[aria-current="page"] { color:var(--ink); background:#fff; box-shadow:0 1px 5px #2731430d; }
    .nav-symbol { font-size:17px; color:#8795aa; } .nav-button[aria-current="page"] .nav-symbol { color:var(--ruby); }
    .nav-note { margin-left:auto; color:var(--muted); font-size:10px; letter-spacing:.3px; }
    .page-heading { padding:30px 0 24px; } h1 { font-size:32px; letter-spacing:-1px; }
    .eyebrow { color:var(--ruby); } .button { transition:background .15s; } .button.primary { background:#293448; color:white; border-color:#293448; }
    .button.primary:hover { background:#3d4960; } .button:disabled { cursor:not-allowed; }
    .fleet-summary { display:grid; grid-template-columns:repeat(4,minmax(0,1fr)); gap:14px; margin-bottom:28px; }
    .metric { text-align:left; border:1px solid var(--line); background:white; border-radius:12px; padding:17px 20px; position:relative; overflow:hidden; color:var(--ink); }
    .metric:before { content:""; position:absolute; top:0; left:18px; right:18px; height:2px; background:var(--accent,#aab5c9); }
    .metric:hover { border-color:#c2cad9; } .metric-label { display:block; color:var(--muted); font-size:11px; font-weight:600; }
    .metric-value { display:block; font-size:29px; letter-spacing:-1px; margin:5px 0 1px; font-weight:650; }
    .metric-detail { display:block; font-size:10px; color:var(--muted); }
    .section-title { display:flex; align-items:center; gap:12px; margin-bottom:15px; } .section-title h2 { font-size:16px; margin:0; letter-spacing:-.3px; }
    .section-title span { color:var(--muted); font-size:11px; }
    .task-card { box-shadow:0 4px 16px #26334203; border-radius:13px; } .task-top { margin-bottom:15px; }
    .task-main { padding:23px; } .task-description { min-height:0; margin-bottom:20px; }
    .counter strong { font-size:30px; } .progress-track { height:6px; } .progress-fill { background:linear-gradient(90deg,#328e88,#7dbca3); }
    .training .progress-fill { background:linear-gradient(90deg,#8961b6,#b0a2db); }
    .card-actions { display:flex; gap:8px; flex-wrap:wrap; margin-top:14px; } .card-actions .button { font-size:11px; padding:6px 10px; }
    .experiment-resources { margin-top:15px; padding-top:12px; } .experiment-resources > summary { color:#60728c; font-size:11px; font-weight:600; }
    .experiment-resource-list { margin-top:12px; } .resource-link { border:0; padding:0; text-align:left; background:none; color:#365774; font:inherit; text-decoration:underline; text-decoration-color:#b8c9db; text-underline-offset:3px; overflow-wrap:anywhere; }
    .resource-link:hover { color:var(--ruby); } .task-title { font-size:20px; }
    .infrastructure { margin-top:0; border-radius:12px; } .infrastructure > summary { cursor:default; }
    .infra-count:after { display:none; } .assignment-tools { gap:12px; background:#f8f9fd; padding:16px; border-radius:9px; }
    .assignment-tools label { color:var(--muted); font-size:11px; } .assignment-tools input,.assignment-tools select,.assignment-select { border-color:#dce2ed; border-radius:7px; font-size:12px; }
    .assignment-tools .button { height:36px; } .assignment-preview { background:#f8f5ff; border-color:#d5c5ef; }
    .assignment-check { accent-color:#7953b0; } #assignment-count { font-size:12px; color:var(--muted); }
    .availability { display:inline-flex; font-size:10px; font-weight:700; padding:4px 7px; border-radius:5px; background:#f0f2f6; color:#667489; }
    .availability.idle { background:#e6f6ef; color:#167765; } .availability.active { background:#eeeafa; color:#7251a2; }
    .availability.unknown { background:#fff4df; color:#85631e; } .availability.provisioning { background:#eaf3fa; color:#34718a; }
    .signal-note { font-size:10px; color:var(--muted); margin-top:5px; max-width:300px; }
    .health-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
    .health-card { border:1px solid var(--line); border-radius:12px; background:white; padding:22px; }
    .health-card h3 { font-size:14px; margin:0 0 12px; } .health-card p { font-size:12px; color:var(--muted); }
    .signal-row { display:flex; justify-content:space-between; gap:15px; padding:10px 0; border-top:1px solid var(--line); font-size:12px; }
    .signal-row strong { text-align:right; } .health-issues { margin-top:18px; }
    .inspector { border:0; margin:0 0 0 auto; padding:0; width:min(640px,100vw); max-width:100vw; height:100dvh; max-height:100dvh; color:var(--ink); background:#f8f9fc; box-shadow:-8px 0 40px #24334a20; }
    .inspector::backdrop { background:#202c4559; backdrop-filter:blur(2px); }
    .inspector-header { padding:25px 26px 20px; background:white; border-bottom:1px solid var(--line); position:sticky; top:0; z-index:3; }
    .inspector-heading { display:flex; gap:12px; justify-content:space-between; align-items:start; } .inspector-heading h2 { font-size:18px; overflow-wrap:anywhere; margin:3px 0 12px; }
    .inspector-controls { display:flex; gap:8px; flex-wrap:wrap; } .inspector-body { padding:22px 26px; }
    .inspector-section { background:white; border:1px solid var(--line); border-radius:10px; padding:18px; margin-bottom:14px; }
    .inspector-section h3 { font-size:13px; margin:0 0 12px; } .inspector-section p { font-size:12px; overflow-wrap:anywhere; }
    .inspector-section .progress-measured { margin-bottom:0; } .inspector-section .signal-row { font-size:11px; }
    .log-view { white-space:pre-wrap; overflow-wrap:anywhere; background:#253044; color:#d9e4f1; padding:14px; max-height:380px; overflow:auto; border-radius:7px; font:11px/1.65 ui-monospace,SFMono-Regular,Consolas,monospace; }
    .inspection-run { border-top:1px solid var(--line); padding-top:14px; margin-top:14px; } .inspection-run > summary { font-size:11px; color:var(--muted); margin-bottom:12px; }
    .log-search { width:100%; border:1px solid var(--line); border-radius:6px; padding:8px; margin-top:8px; font-size:12px; }
    .run-link { display:inline-flex; align-items:center; gap:6px; color:#6c4d9b; font-size:12px; margin:0 12px 8px 0; }
    .inspector-empty { font-size:12px; color:var(--muted); padding:12px 0; } .inspector-error { color:#ac3d53; }
    footer { margin-top:22px; border-top:1px solid var(--line); }
    .spectrum { height:3px; background:linear-gradient(90deg,#cf718d,#d6a7e5,#a9b7ef,#70cdc6,#aacc8f,#edc991); opacity:.8; }
    @media (min-width:1550px) { .task-grid { grid-template-columns:repeat(3,minmax(0,1fr)); } }
    @media (max-width:900px) { .shell { padding:0 24px; } .nav-note { display:none; } .fleet-summary { gap:10px; } .metric { padding:14px; } }
    @media (max-width:600px) { .shell { padding:0 16px; } .masthead { height:70px; } .brand { font-size:16px; } .connection { font-size:10px; }
      .nav { justify-content:space-between; gap:3px; flex-wrap:wrap; } .nav-button { font-size:10px; padding:9px 7px; gap:5px; } .nav-symbol { font-size:13px; }
      .fleet-summary { grid-template-columns:repeat(2,minmax(0,1fr)); margin-bottom:20px; } .metric-value { font-size:26px; } .metric-detail { font-size:9px; }
      .page-heading { align-items:start; gap:12px; } h1 { font-size:27px; } .page-heading .button { padding:8px; font-size:10px; }
      .task-main { padding:20px; } .health-grid { grid-template-columns:1fr; } .experiment-filters { gap:9px; }
      .experiment-filters label:last-of-type { width:100%; } #experiment-search { flex:1; } .inspector-header { padding:20px; } .inspector-body { padding:16px; }
      .assignment-tools { padding:12px; } .assignment-tools label { width:100%; } .assignment-tools input,.assignment-tools select { width:100%; max-width:none; }
    }
  </style>
</head>
<body>
<div class="spectrum" aria-hidden="true"></div>
<div class="shell">
  <header class="masthead">
    <div class="brand"><span class="brand-mark" aria-hidden="true"><i></i><i></i><i></i><i></i></span>Calibarn<span class="project">TPU control board</span></div>
    <div id="connection" class="connection" role="status"><span class="connection-dot" aria-hidden="true"></span><span id="connection-label">Connecting…</span></div>
  </header>
  <nav class="nav" aria-label="Main navigation">
    <button class="nav-button" type="button" data-view="experiments" aria-current="page"><span class="nav-symbol" aria-hidden="true"><svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.2"><path d="m8 1 6 7-6 7-6-7Z"/><path d="M2 8h12M8 1v14"/></svg></span>Experiments</button>
    <button class="nav-button" type="button" data-view="fleet"><span class="nav-symbol" aria-hidden="true"><svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.2"><rect x="1.5" y="1.5" width="5" height="5" rx="1"/><rect x="9.5" y="1.5" width="5" height="5" rx="1"/><rect x="1.5" y="9.5" width="5" height="5" rx="1"/><rect x="9.5" y="9.5" width="5" height="5" rx="1"/></svg></span>TPU fleet</button>
    <button class="nav-button" type="button" data-view="assignments"><span class="nav-symbol" aria-hidden="true"><svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.2"><path d="M2 5h12m-3-3 3 3-3 3M14 11H2m3-3-3 3 3 3"/></svg></span>Assignments</button>
    <button class="nav-button" type="button" data-view="health"><span class="nav-symbol" aria-hidden="true"><svg viewBox="0 0 16 16" width="16" height="16" fill="none" stroke="currentColor" stroke-width="1.2"><circle cx="8" cy="8" r="6.5"/><path d="M2 8h3l2-3 2 6 2-3h3"/></svg></span>Observation health</button>
    <span class="nav-note">CAPACITY · WORKLOAD · EVIDENCE</span>
  </nav>
  <main>
    <section class="page-heading" aria-labelledby="page-title">
      <div><p class="eyebrow" id="page-eyebrow">Experiment workspace</p><h1 id="page-title">Experiments</h1><p class="subtitle" id="page-subtitle">Follow your experiments from the first step to the final result.</p></div>
      <button id="refresh" class="button" type="button">Refresh view</button>
    </section>
    <section id="fleet-summary" class="fleet-summary" aria-label="TPU activity overview"></section>
    <div id="summary" class="summary-strip" aria-label="Workload summary"></div>
    <div id="experiment-filters" class="experiment-filters" role="group" aria-label="Experiment filters">
      <label>Status <select id="experiment-status"><option value="open">Active experiments</option><option value="all">All statuses</option><option value="running">Running</option><option value="waiting">Waiting</option><option value="unverified">Unverified</option><option value="completed">Completed</option></select></label>
      <label>Type <select id="experiment-type"><option value="all">All types</option><option value="training">Training</option><option value="inference">Inference evaluation</option></select></label>
      <label>Search experiments <input id="experiment-search" type="search" placeholder="Name or experiment ID…" autocomplete="off"></label>
      <button id="clear-filters" class="button" type="button">Clear filters</button>
      <span id="filter-count" class="filter-count" role="status"></span>
    </div>
    <div id="banner" class="banner" role="alert" hidden></div>
    <p id="completion-message" class="observed" role="status" tabindex="-1" hidden></p>
    <section id="experiments" class="task-grid" aria-label="Experiment workloads"><p class="empty">Reading controller observations…</p></section>
    <details id="infrastructure" class="infrastructure" open hidden>
      <summary><span class="infrastructure-heading">TPU fleet<span class="infrastructure-description">Actual activity, capacity reservations, and observation freshness</span></span><span id="infra-count" class="infra-count">Loading</span></summary>
      <div class="infra-body">
        <div class="infra-tools">
          <div class="tabs" role="tablist" aria-label="Infrastructure view">
            <button class="tab" id="tab-capacity" type="button" role="tab" aria-selected="true" aria-controls="infrastructure-panel" data-tab="capacity">Capacity</button>
            <button class="tab" id="tab-resources" type="button" role="tab" aria-selected="false" aria-controls="infrastructure-panel" tabindex="-1" data-tab="resources">Resources</button>
            <button class="tab" id="tab-attention" type="button" role="tab" aria-selected="false" aria-controls="infrastructure-panel" tabindex="-1" data-tab="attention">Attention</button>
          </div>
          <label><input id="show-historical-resources" type="checkbox"> Show historical entries</label>
          <label class="search"><span>Filter</span><input id="search" type="search" placeholder="Name, region, or state…" autocomplete="off"></label>
        </div>
        <div id="infrastructure-panel" role="tabpanel" aria-labelledby="tab-capacity" tabindex="0"></div>
        <p class="table-note">A granted TPU or a running capacity hold is not evidence that a workload is running.</p>
      </div>
    </details>
    <details id="assignments" class="infrastructure" open hidden>
      <summary><span class="infrastructure-heading">Assign workloads<span class="infrastructure-description">1. Select TPUs  ·  2. Choose an experiment  ·  3. Review and queue</span></span></summary>
      <div class="infra-body">
        <p class="table-note">Preview first, then queue assignments. This does not immediately launch or stop a workload. The scheduler rechecks ownership, region, topology, and runtime support. Running workloads are never preempted here.</p>
        <div class="assignment-tools">
          <label>Filter TPUs<input id="assignment-search" type="search" placeholder="Name, region or device…"></label>
          <label>Resources<select id="assignment-scope"><option value="capacity">Provisioned TPUs (verify before use)</option><option value="idle">Verified idle devices</option><option value="unknown">Needs verification</option><option value="all">All recorded resources</option></select></label>
          <label>Experiment for selected TPUs<select id="assignment-bulk"><option value="">Choose experiment…</option></select></label>
          <button id="assignment-set" class="button" type="button">Set selected</button>
          <button id="assignment-clear" class="button" type="button">Clear draft</button>
          <button id="assignment-review" class="button primary" type="button">Preview assignments</button>
        </div>
        <p id="assignment-count" role="status"></p>
        <p id="assignment-message" role="status" class="assignment-error"></p>
        <div id="assignment-table"></div>
        <section id="assignment-preview" class="assignment-preview" aria-label="Assignment confirmation" hidden>
          <h3>Review assignments</h3><div id="assignment-preview-rows"></div>
          <p id="assignment-expiry"></p>
          <button id="assignment-apply" class="button primary" type="button">Confirm and queue assignments</button>
          <button id="assignment-cancel" class="button" type="button">Back to editing</button>
        </section>
        <details><summary>Assignment request history</summary><div id="assignment-history"></div></details>
      </div>
    </details>
    <section id="health" hidden aria-label="Observation health"></section>
    <footer><span>Calibarn palette · observations stay local · all times UTC</span><span id="updated">All times UTC · refresh every 5 seconds</span></footer>
  </main>
</div>
<dialog id="completion-dialog" aria-labelledby="completion-title" aria-describedby="completion-description" style="max-width:520px;border:1px solid #dce2ed;border-radius:12px;padding:24px">
  <h2 id="completion-title">Mark experiment complete?</h2>
  <p id="completion-name"></p>
  <p id="completion-description">This ends future scheduling for this experiment. Its idle TPUs with running capacity holders will be reassigned to compatible active experiments. Busy or unverified TPUs remain protected until they can be safely released.</p>
  <p id="completion-error" class="assignment-error" role="alert"></p>
  <div class="card-actions"><button id="completion-cancel" class="button" type="button">Cancel</button><button id="completion-confirm" class="button primary" type="button">Mark complete and reassign TPUs</button></div>
</dialog>
<dialog id="inspector" class="inspector" aria-labelledby="inspector-title">
  <div class="inspector-header"><p class="eyebrow">TPU inspection</p><nav id="inspector-breadcrumb" class="observed" aria-label="Inspection breadcrumb"></nav><div class="inspector-heading"><h2 id="inspector-title">Resource</h2><button class="button" id="inspector-close" type="button" aria-label="Close TPU inspection">Close</button></div><div class="inspector-controls"><button class="button" id="inspector-refresh" type="button">Refresh recorded view</button><button class="button" id="inspector-verify" type="button">Verify TPU now</button><button class="button primary" id="inspector-assign" type="button">Assign experiment</button></div><p class="observed" id="inspector-observed"></p><p class="observed" id="inspector-verification" role="status"></p><label class="observed"><input id="inspection-follow" type="checkbox" checked> Follow recorded updates</label></div>
  <div id="inspector-body" class="inspector-body"></div>
</dialog>
<script>
'use strict';
const $ = id => document.getElementById(id);
const make = (tag, cls, text) => { const node=document.createElement(tag); if(cls)node.className=cls; if(text!==undefined)node.textContent=text; return node; };
const number = value => Number.isFinite(value) ? value.toLocaleString('en-US') : '—';
const date = value => Number.isFinite(value) && value>0 ? new Date(value*1000).toISOString().replace('T',' ').slice(0,19)+' UTC' : 'Not observed';
const age = value => { if(!Number.isFinite(value)||value<=0)return 'unknown freshness'; const seconds=Math.max(0,Math.floor(Date.now()/1000-value)); return seconds<60 ? seconds+'s ago' : seconds<3600 ? Math.floor(seconds/60)+'m ago' : Math.floor(seconds/3600)+'h ago'; };
const states={PROGRESSING:['progressing','Progressing'],ACTIVE_PROCESS:['active','Process active'],UNVERIFIED:['unverified','Unverified'],WAITING:['waiting','Waiting'],COMPLETED:['completed','Completed']};
const resourceDetailsOpen=new Set();
let snapshot=null, disconnected=false, lastSuccess=null, pending=false, timer=null, currentTab='resources', visibleRows=20;
let assignmentData=null, assignmentBusy=false, assignmentPreview=null;
const assignmentDraft=new Map(), assignmentSelected=new Set();
let completingExperiment=null, completionBusy=false;
function openCompletion(experiment){
  if(completionBusy||disconnected||!assignmentData)return;
  completingExperiment=experiment.experiment_id;
  $('completion-name').textContent=experiment.title||experiment.experiment_id;
  $('completion-error').textContent='';$('completion-dialog').showModal();
}
$('completion-cancel').onclick=()=>$('completion-dialog').close();
$('completion-dialog').addEventListener('cancel',event=>{if(completionBusy)event.preventDefault()});
$('completion-confirm').onclick=async()=>{
  if(completionBusy||!completingExperiment||!assignmentData||disconnected)return;
  completionBusy=true;$('completion-confirm').disabled=true;$('completion-cancel').disabled=true;
  const id=completingExperiment,controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),15000);
  try{
    const response=await fetch('/api/experiments/'+encodeURIComponent(id)+'/complete',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json','X-CSRF-Token':assignmentData.csrf_token},body:'{}',signal:controller.signal});
    const result=await response.json();if(!response.ok)throw new Error(result.error||'HTTP '+response.status);
    for(const [rid,eid] of assignmentDraft)if(eid===id)assignmentDraft.delete(rid);
    invalidateAssignmentPreview();
    const local=snapshot?.experiments.find(e=>e.experiment_id===id);
    if(local){local.lifecycle='COMPLETED';local.completed_at=result.completed_at;local.activity={state:'COMPLETED',label:'Completed',reason:'Marked complete from the control board.'}}
    const choice=assignmentData.experiments.find(e=>e.experiment_id===id);if(choice)choice.lifecycle='COMPLETED';
    $('completion-dialog').close();$('completion-message').hidden=false;$('completion-message').textContent=result.message;$('completion-message').focus({preventScroll:true});
    render();await refresh();
  }catch(error){$('completion-error').textContent=error.name==='AbortError'?'The request timed out. Refresh to check completion before retrying.':error.message}
  finally{clearTimeout(timeout);completionBusy=false;$('completion-confirm').disabled=false;$('completion-cancel').disabled=false}
};
function assignmentOptions(select,resource=null){
  select.replaceChildren(new Option('Choose experiment…',''));
  for(const e of assignmentData?.experiments||[]){
    const compatible=!resource||((e.compatible_accelerators||[]).includes(resource.accelerator)&&(e.allowed_regions||[]).includes(resource.region||String(resource.zone||'').replace(/-[^-]+$/,'')));
    const option=new Option(e.title+(e.lifecycle!=='ACTIVE'?' · '+e.lifecycle:!compatible?' · incompatible':''),e.experiment_id);
    option.disabled=e.lifecycle!=='ACTIVE'||!compatible;select.add(option);
  }
}
function invalidateAssignmentPreview(){assignmentPreview=null;$('assignment-preview').hidden=true;}
function assignmentCounts(){
  $('assignment-count').textContent=assignmentSelected.size+' selected · '+assignmentDraft.size+' draft assignments · '+(assignmentData?.requests||[]).filter(r=>r.status==='PENDING').length+' pending requests';
  $('assignment-review').disabled=assignmentBusy||disconnected||!assignmentData||!assignmentDraft.size;
  $('assignment-set').disabled=assignmentBusy||!assignmentData||!assignmentSelected.size;
  $('assignment-apply').disabled=assignmentBusy||disconnected||!assignmentPreview?.can_apply||Date.now()/1000>=assignmentPreview.expires_at;
}
function assignmentResources(){
  const q=$('assignment-search').value.trim().toLowerCase();
  const scope=$('assignment-scope').value;return (snapshot?.resources||[]).filter(r=>(scope==='all'||scope==='idle'&&resourceAvailability(r).state==='IDLE'||scope==='unknown'&&resourceAvailability(r).state==='UNKNOWN'||scope==='capacity'&&(r.cloud_state==='READY'||['READY','BUSY'].includes(r.jobman_state)))&&(!q||[r.tpu_name,r.resource_id,r.zone,r.region,r.accelerator].some(v=>String(v||'').toLowerCase().includes(q))));
}
function renderAssignments(force=false){
  assignmentCounts();if(!snapshot)return;
  // Auto-refresh must not destroy an open dropdown, text caret or keyboard focus.
  if(!force&&$('assignments').contains(document.activeElement))return;
  const bulk=$('assignment-bulk'),previous=bulk.value;assignmentOptions(bulk);bulk.value=previous;
  const root=$('assignment-table');root.replaceChildren();const resources=assignmentResources();
  const wrap=make('div','table-wrap'),table=make('table'),head=make('thead'),tr=make('tr');
  const all=make('input','assignment-check');all.type='checkbox';all.setAttribute('aria-label','Select all filtered resources');all.checked=resources.length>0&&resources.every(r=>assignmentSelected.has(r.resource_id));all.indeterminate=!all.checked&&resources.some(r=>assignmentSelected.has(r.resource_id));
  all.onchange=()=>{for(const r of resources){if(all.checked)assignmentSelected.add(r.resource_id);else assignmentSelected.delete(r.resource_id)}renderAssignments(true)};
  const th=make('th');th.append(all);tr.append(th);for(const title of ['TPU / topology','Current assignment / evidence','New experiment'])tr.append(make('th','',title));head.append(tr);table.append(head);
  const body=make('tbody');for(const r of resources){
    const row=make('tr'),check=make('input','assignment-check');check.type='checkbox';check.checked=assignmentSelected.has(r.resource_id);check.setAttribute('aria-label','Select '+r.resource_id);check.onchange=()=>{if(check.checked)assignmentSelected.add(r.resource_id);else assignmentSelected.delete(r.resource_id);assignmentCounts()};const cell=make('td');cell.append(check);row.append(cell);
    const name=make('td');name.append(inspectButton(r),make('div','observed',[r.accelerator,r.zone].filter(Boolean).join(' · ')));row.append(name);
    const current=(snapshot.experiments||[]).find(e=>e.experiment_id===r.assigned_experiment_id);const evidence=make('td');evidence.append(make('div','',current?.title||r.assigned_experiment_id||'Unassigned'),make('div','observed',resourceAvailability(r).label+' · '+resourceAvailability(r).reason));row.append(evidence);
    const select=make('select','assignment-select');select.setAttribute('aria-label','New experiment for '+r.resource_id);assignmentOptions(select,r);select.value=assignmentDraft.get(r.resource_id)||'';select.disabled=!assignmentData||assignmentBusy;select.onchange=()=>{if(select.value)assignmentDraft.set(r.resource_id,select.value);else assignmentDraft.delete(r.resource_id);invalidateAssignmentPreview();assignmentCounts()};const target=make('td');target.append(select);row.append(target);body.append(row);
  }table.append(body);wrap.append(table);root.append(wrap);if(!resources.length)root.append(make('p','empty','No matching resources.'));
  const history=$('assignment-history');history.replaceChildren();for(const r of (assignmentData?.requests||[]).slice(-20).reverse()){const entry=make('details'),summary=make('summary','',r.request_id.slice(0,12)+' · '+r.status+' · '+(r.reason||r.detail||'Scheduler rechecks pending requests.'));entry.append(summary);for(const a of r.assignments||[]){const title=assignmentData.experiments.find(e=>e.experiment_id===a.experiment_id)?.title||a.experiment_id;entry.append(make('p','mono',a.resource_id+' → '+title))}history.append(entry);}
  if(!assignmentData?.requests?.length)history.append(make('p','observed','No assignment requests yet.'));
}
async function assignmentPost(path,body){
  const response=await fetch('/api/assignments/'+path,{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json','X-CSRF-Token':assignmentData.csrf_token},body:JSON.stringify(body)});
  const value=await response.json();if(!response.ok)throw new Error(value.error||'HTTP '+response.status);return value;
}
$('assignment-search').oninput=()=>renderAssignments(true);$('assignment-scope').onchange=()=>renderAssignments(true);
$('assignment-set').onclick=()=>{
  const id=$('assignment-bulk').value,e=assignmentData?.experiments.find(e=>e.experiment_id===id);if(!e||e.lifecycle!=='ACTIVE')return;
  let skipped=0;for(const rid of assignmentSelected){const r=snapshot.resources.find(r=>r.resource_id===rid);if(r&&(e.compatible_accelerators||[]).includes(r.accelerator)&&(e.allowed_regions||[]).includes(r.region||String(r.zone||'').replace(/-[^-]+$/,'')))assignmentDraft.set(rid,id);else skipped++}
  $('assignment-message').textContent=skipped?skipped+' incompatible selections skipped. Preview checks ownership and runtime support.':'';invalidateAssignmentPreview();renderAssignments(true);
};
$('assignment-clear').onclick=()=>{assignmentDraft.clear();assignmentSelected.clear();invalidateAssignmentPreview();$('assignment-message').textContent='';renderAssignments(true)};
$('assignment-cancel').onclick=invalidateAssignmentPreview;
$('assignment-review').onclick=async()=>{
  if(assignmentBusy||!assignmentData||!assignmentDraft.size)return;assignmentBusy=true;assignmentCounts();$('assignment-message').textContent='';
  try{const draft=JSON.stringify([...assignmentDraft]);const result=await assignmentPost('preview',{assignments:[...assignmentDraft].map(([resource_id,experiment_id])=>({resource_id,experiment_id}))});if(draft!==JSON.stringify([...assignmentDraft]))throw new Error('Draft changed during preview; preview again.');assignmentPreview=result;const root=$('assignment-preview-rows');root.replaceChildren();for(const r of assignmentPreview.rows){const title=assignmentData.experiments.find(e=>e.experiment_id===r.experiment_id)?.title||r.experiment_id;root.append(make('p',r.blocked_reasons.length?'assignment-error':'',r.resource_id+' → '+title+' · '+(r.blocked_reasons.length?r.blocked_reasons.join('; '):['Eligible to queue; scheduler will recheck.',...(r.warnings||[])].join(' '))))}$('assignment-expiry').textContent='Preview expires '+date(assignmentPreview.expires_at)+'. Nothing starts merely by queueing this request.';$('assignment-preview').hidden=false;}
  catch(e){invalidateAssignmentPreview();$('assignment-message').textContent=e.message}finally{assignmentBusy=false;assignmentCounts()}
};
$('assignment-apply').onclick=async()=>{
  if(assignmentBusy||!assignmentPreview?.can_apply||Date.now()/1000>=assignmentPreview.expires_at)return;assignmentBusy=true;assignmentCounts();
  try{const value=await assignmentPost('apply',{preview_token:assignmentPreview.preview_token});$('assignment-message').textContent='Queued '+value.request.request_id+'. Not yet running; check request history and workload evidence.';assignmentDraft.clear();assignmentSelected.clear();invalidateAssignmentPreview();assignmentData.requests.push(...(value.requests||[value.request]));}
  catch(e){invalidateAssignmentPreview();$('assignment-message').textContent='Assignment was not confirmed: '+e.message+'. Refresh request history before retrying.'}finally{assignmentBusy=false;renderAssignments(true)}
};
function activity(value) {
  const a=value || {state:'UNVERIFIED',label:'Unverified',reason:'No workload evidence has been recorded.',observed_at:null};
  if(disconnected)return {...a,state:'UNVERIFIED',label:'Last known · disconnected',reason:'Controller connection lost. The observations below are historical, not current.'};
  if(Number.isFinite(a.observed_at) && a.observed_at>Date.now()/1000)
    return {...a,state:'UNVERIFIED',label:'Invalid observation time',reason:'The workload observation is dated in the future. Current activity is unverified.'};
  if(['PROGRESSING','ACTIVE_PROCESS'].includes(a.state) && (!Number.isFinite(a.observed_at)||Date.now()/1000-a.observed_at>=120))
    return {...a,state:'UNVERIFIED',label:'Stale observation',reason:'No fresh workload observation within two minutes. Current activity is unverified.'};
  return a;
}
function badge(value) { const a=activity(value), [cls,label]=states[a.state]||states.UNVERIFIED; return make('span','badge '+cls,a.label||label); }
function progressUnit(value,kind) { return value==='optimizer_steps'||kind==='training' ? 'optimizer steps' : 'predictions'; }
function progressEvidence(progress,source) {
  const p=progress||{}, s=source||{}, observed=s.progress_observed_at??p.observed_at??null;
  const valid=Number.isFinite(observed)&&observed>0&&observed<=Date.now()/1000, declared=s.progress_freshness??p.freshness??'unknown';
  if(s.lifecycle==='COMPLETED' && Number.isFinite(p.completed) && Number.isFinite(p.total) && p.total>0 && p.completed===p.total)
    return {freshness:'final',label:'Final recorded result'+(valid?' · measured '+date(observed):'')+(disconnected?' · controller disconnected':'')};
  let freshness=!valid?'unknown':declared==='fresh'&&Date.now()/1000-observed<120?'fresh':declared==='unknown'?'unknown':'stale';
  if(disconnected)freshness='unknown';
  const label=valid?'Last measured '+date(observed)+' · '+(disconnected?'last known':freshness+' counter'):'No verified progress measurement has been recorded.';
  return {freshness,label};
}
function lastChange(value) {
  const timestamp=value?.last_change_at;
  return Number.isFinite(timestamp)&&timestamp>0&&timestamp<=Date.now()/1000?'Last progress increase '+date(timestamp):null;
}
function progressNode(progress,kind,label,source) {
  const p=progress||{}, complete=Number.isFinite(p.completed)?p.completed:null, total=Number.isFinite(p.total)&&p.total>0?p.total:null;
  const percentage=complete!==null && total!==null ? Math.max(0,Math.min(100,complete/total*100)):null;
  const measured=progressEvidence(p,source), unit=progressUnit(p.unit,kind), root=make('div','progress-block '+measured.freshness), head=make('div','progress-head'), counter=make('div','counter');
  counter.append(make('strong','',complete===null?'Not measured':number(complete)),make('span','',total!==null?(complete===null?' · target ':' / ')+number(total):''));
  head.append(counter,make('span','percentage',percentage===null?'':percentage.toFixed(1)+'%'));
  const track=make('div','progress-track'); track.hidden=percentage===null;track.setAttribute('role','progressbar');track.setAttribute('aria-label',label+' '+unit);track.setAttribute('aria-valuemin','0');
  if(total!==null)track.setAttribute('aria-valuemax',String(total));
  if(complete!==null&&total!==null)track.setAttribute('aria-valuenow',String(Math.min(complete,total)));
  track.setAttribute('aria-valuetext',complete===null?'Progress not measured':number(complete)+(total!==null?' of '+number(total):'')+' '+unit);
  const fill=make('span','progress-fill');fill.style.width=(percentage??0)+'%';track.append(fill);
  const caption=make('div','progress-caption');caption.append(make('span','',unit[0].toUpperCase()+unit.slice(1)),make('span','',label));
  root.append(head,track,caption,make('div','progress-measured '+measured.freshness,measured.label));return root;
}
function shardRow(shard,kind) {
  const row=make('div','shard-row'), top=make('div','shard-top');top.append(make('span','shard-name',shard.shard_id||'Shard'),badge(shard.activity));
  const p=shard.progress||{}, unit=progressUnit(p.unit,kind);
  row.append(top,make('div','shard-progress',number(p.completed)+' / '+number(p.total)+' '+unit));
  row.append(make('div','shard-meta',progressEvidence(p,shard).label));
  if(shard.retained_progress && Number.isFinite(shard.retained_progress.completed))row.append(make('div','shard-meta',number(shard.retained_progress.completed)+' predictions retained for recovery'));
  row.append(shard.resource_id?inspectButton(shard):make('div','shard-meta mono',shard.tpu_name||'No TPU assigned'),make('div','shard-meta',shard.zone||'Region unobserved'));
  const a=activity(shard.activity);row.append(make('div','shard-meta',a.reason||'No activity evidence'),make('div','observed',date(shard.observed_at||a.observed_at)+' · '+age(shard.observed_at||a.observed_at)));
  const changed=lastChange(a);if(changed)row.append(make('div','observed',changed));
  return row;
}
function resourceCloudLabel(resource) {
  const state=resource.cloud_state||'Not observed', observed=resource.cloud_observed_at;
  if(disconnected)return 'Last known: '+state+' · disconnected';
  if(resource.cloud_error)return 'Check failed · last known '+state;
  const valid=Number.isFinite(observed)&&observed>0&&observed<=Date.now()/1000;
  const fresh=valid&&resource.cloud_freshness==='fresh'&&Date.now()/1000-observed<120;
  return state+(fresh?' · fresh':valid?' · stale':' · unverified');
}
function experimentResources(experiment) {
  const root=make('details','experiment-resources'), resources=experiment.assigned_resources||[];root.dataset.resourceExperiment=experiment.experiment_id;
  root.setAttribute('aria-label','TPU resources for '+(experiment.title||experiment.experiment_id));
  root.append(make('summary','', 'Assigned TPUs · '+resources.length));root.open=resourceDetailsOpen.has(experiment.experiment_id);root.addEventListener('toggle',()=>{if(root.open)resourceDetailsOpen.add(experiment.experiment_id);else resourceDetailsOpen.delete(experiment.experiment_id)});
  if(!resources.length){
    root.append(make('p','observed',experiment.lifecycle==='COMPLETED'?'No current TPU assignments. Historical placements are in workload details below.':'No TPU resources are currently assigned.'));
    return root;
  }
  const list=make('div','experiment-resource-list');list.tabIndex=0;
  list.setAttribute('aria-label','Assigned TPU resource statuses');
  resources.forEach(resource=>{
    const row=make('div','experiment-resource');
    row.append(inspectButton(resource));
    row.append(make('div','', [resource.accelerator,resource.zone||resource.region].filter(Boolean).join(' · ')||'Topology and location not recorded'));
    const status=make('div','resource-status');
    status.append(make('span','','Cloud: '+resourceCloudLabel(resource)),make('span','','Scheduler: '+(disconnected?'Last known ':'')+(resource.job_status||resource.jobman_state||'Not recorded')));
    row.append(status);
    const workload=resource.workload_activity;
    row.append(make('div','','Workload: '+(workload?activity(workload).label:'No workload observation')));
    row.append(make('div','observed','Cloud observed '+date(resource.cloud_observed_at)+' · '+age(resource.cloud_observed_at)));
    if(resource.cloud_error)row.append(make('div','','Cloud check: '+resource.cloud_error));
    list.append(row);
  });
  root.append(list);return root;
}
function kindIcon(kind){
  const root=make('span','kind-icon'),svg=document.createElementNS('http://www.w3.org/2000/svg','svg');svg.setAttribute('viewBox','0 0 16 16');svg.setAttribute('width','13');svg.setAttribute('height','13');svg.setAttribute('fill','none');svg.setAttribute('stroke','currentColor');svg.setAttribute('stroke-width','1.4');svg.setAttribute('aria-hidden','true');const path=document.createElementNS('http://www.w3.org/2000/svg','path');path.setAttribute('d',kind==='training'?'M2 13V3m0 10h12M4 10l3-3 3 1 3-5':'M2 4h12M2 8h9M2 12h12');svg.append(path);root.append(svg);return root;
}
function taskCard(experiment,opened) {
  const kind=experiment.task_kind==='training'?'training':'inference', a=activity(experiment.activity), shards=experiment.shard_details||[];
  const canonical=shards.filter(s=>s.role!=='replica'&&s.role!=='shared-worker'), replicas=shards.filter(s=>s.role==='replica'), shared=shards.filter(s=>s.role==='shared-worker');
  const current=canonical.filter(s=>['LAUNCHING','RUNNING','UNKNOWN'].includes(s.state)),candidates=current.length?current:canonical;
  const primary=current.find(s=>s.shard_id==='seed-0')||[...candidates].sort((a,b)=>(b.created_at||0)-(a.created_at||0))[0], p=experiment.progress;
  const card=make('article','task-card '+kind+(a.state==='UNVERIFIED'?' unverified':'')), main=make('div','task-main'), top=make('div','task-top'), type=make('span','kind '+kind);
  type.append(kindIcon(kind),make('span','',kind==='training'?'Training':'Inference evaluation'));
  top.append(type,badge(experiment.activity));main.append(top);
  const title=make('h2','task-title',experiment.title||experiment.experiment_id);main.append(title);
  main.append(make('p','task-description',experiment.description||experiment.experiment_id));
  main.append(progressNode(p,kind,shared.length||experiment.shared_inference?'Experiment total · deduplicated':'Experiment total',experiment));
  const evidence=make('div','evidence');evidence.append(make('p','evidence-label','Activity evidence'),make('p','',a.reason||'No fresh workload evidence is available.'));main.append(evidence);
  const completed=experiment.activity?.state==='COMPLETED', tpu=primary?.tpu_name||experiment.tpu_name;
  const placement=make('div','placement'), target=make('span','mono',shared.length?'Shared worker placements below':tpu?(completed?'Completed on '+tpu:tpu):(completed?'Completed · no active TPU required':'No confirmed workload placement'));placement.append(target);main.append(placement);
  main.append(make('div','observed','Activity observed '+date(a.observed_at)+' · '+age(a.observed_at)));
  if(a.source==='independent-worker-observer')main.append(make('div','observed','Automatic worker check '+age(a.checked_at)));
  const changed=lastChange(a);if(changed)main.append(make('div','observed',changed));
  main.append(experimentResources(experiment));
  if(experiment.lifecycle==='COMPLETED'){
    const remaining=(experiment.assigned_resources||[]).length;
    main.append(make('p','observed',remaining?remaining+' TPU allocation'+(remaining===1?'':'s')+' pending reassignment. Idle held TPUs move when compatible work is available; busy or unverified owners remain protected.':'No TPU allocations pending reassignment.'));
  }
  const actions=make('div','card-actions');
  if(experiment.lifecycle!=='COMPLETED'){
    const complete=make('button','button','Mark complete');complete.type='button';complete.disabled=completionBusy||disconnected||!assignmentData;
    complete.setAttribute('aria-label','Mark '+(experiment.title||experiment.experiment_id)+' complete');complete.onclick=()=>openCompletion(experiment);actions.append(complete);
  }
  const allocate=make('button','button','Assign TPUs →');allocate.type='button';allocate.onclick=()=>{setView('assignments');$('assignment-bulk').value=experiment.experiment_id;$('assignment-bulk').focus()};if(experiment.lifecycle==='ACTIVE')actions.append(allocate);if(primary?.resource_id){const inspect=inspectButton({resource_id:primary.resource_id,tpu_name:'Inspect workload →'});actions.append(inspect)}main.append(actions);
  card.append(main);
  if(shards.length){
    const detail=make('details','replicas');detail.dataset.experiment=experiment.experiment_id;detail.open=opened.has(experiment.experiment_id);
    const label=[canonical.length?canonical.length+' workload shard'+(canonical.length===1?'':'s'):null,shared.length?shared.length+' shared worker'+(shared.length===1?'':'s'):null,replicas.length?replicas.length+' replica'+(replicas.length===1?'':'s'):null].filter(Boolean).join(' · ')+' · details';
    detail.append(make('summary','',label));const list=make('div','replica-list');
    canonical.forEach(shard=>list.append(shardRow(shard,kind)));
    shared.forEach(shard=>list.append(shardRow(shard,kind)));
    replicas.forEach(shard=>list.append(shardRow(shard,kind)));
    detail.append(list);card.append(detail);
  }
  return card;
}
function historicalResource(resource, experiments) {
  if(resource.cloud_error||resource.vm_state!=='NOT_FOUND'||resource.queued_resource_state!=='NOT_FOUND')return false;
  const owner=resource.reservation?.experiment_id||resource.assigned_experiment_id;
  return !experiments.some(e=>e.experiment_id===owner&&(e.lifecycle||'ACTIVE')==='ACTIVE');
}
function visibleFleetResources(s) {
  const rows=s.resources||[];
  return $('show-historical-resources').checked?rows:rows.filter(r=>!historicalResource(r,s.experiments||[]));
}
function attentionRows(s) {
  const rows=visibleFleetResources(s).filter(r=>r.mismatch||r.cloud_error).map(r=>[r.resource_id,r.assigned_experiment_id||'Unassigned',r.mismatch||r.cloud_error]);
  (s.errors||s.queue_errors||[]).forEach(error=>rows.push(['Registry','—',typeof error==='string'?error:JSON.stringify(error)]));
  return rows;
}
function allocationEvidence(resource) {
  const observed=resource.autostart_observed_at, state=resource.autostart_state||'UNKNOWN';
  const valid=Number.isFinite(observed)&&observed>0&&observed<=Date.now()/1000;
  const fresh=!disconnected&&valid&&resource.autostart_freshness==='fresh'&&Date.now()/1000-observed<300;
  const prefix=fresh?'':disconnected?'Last known allocation · ':'Unverified allocation · last recorded ';
  const reason=resource.autostart_reason||'No allocation decision recorded.';
  return prefix+state+' · '+reason+' · '+(valid?'Observed '+date(observed):'Observation time unknown');
}
function experimentGroup(experiment) {
  const state=activity(experiment.activity).state;
  if(state==='COMPLETED')return 'completed';
  if(['PROGRESSING','ACTIVE_PROCESS'].includes(state))return 'running';
  return state==='WAITING'?'waiting':'unverified';
}
function filteredExperiments(experiments) {
  const status=$('experiment-status').value, kind=$('experiment-type').value, term=$('experiment-search').value.trim().toLowerCase();
  const rank={running:0,waiting:1,unverified:2,completed:3};
  return experiments.filter(e=>(status==='all'||status==='open'&&(e.lifecycle||'ACTIVE')==='ACTIVE'&&experimentGroup(e)!=='completed'||experimentGroup(e)===status)
    &&(kind==='all'||(e.task_kind==='training'?'training':'inference')===kind)
    &&(!term||[e.title,e.experiment_id].some(v=>String(v||'').toLowerCase().includes(term))))
    .sort((a,b)=>rank[experimentGroup(a)]-rank[experimentGroup(b)]
      ||String(a.title||a.experiment_id).localeCompare(String(b.title||b.experiment_id)));
}
function renderTasks() {
  if(!snapshot)return;
  const focusedSummary=document.activeElement?.matches('.replicas > summary')?document.activeElement.parentElement.dataset.experiment:null;if(!disconnected&&$('experiments').contains(document.activeElement)&&!focusedSummary)return;
  const experiments=snapshot.experiments||[], opened=new Set([...document.querySelectorAll('.replicas[open]')].map(d=>d.dataset.experiment));
  const visible=filteredExperiments(experiments);
  const root=$('experiments');root.replaceChildren();visible.forEach(e=>root.append(taskCard(e,opened)));
  $('filter-count').textContent=visible.length+' of '+experiments.length+' experiments';
  if(focusedSummary){const detail=[...root.querySelectorAll('.replicas')].find(d=>d.dataset.experiment===focusedSummary);detail?.querySelector('summary')?.focus({preventScroll:true});}
  if(!visible.length)root.append(make('p','empty',experiments.length?'No experiments match these filters.':'No experiments are registered.'));
  const counts={PROGRESSING:0,ACTIVE_PROCESS:0,WAITING:0,UNVERIFIED:0,COMPLETED:0};visible.forEach(e=>{const state=activity(e.activity).state;counts[state]=(counts[state]||0)+1;});
  const summary=$('summary');summary.replaceChildren();
  [[visible.length,'experiments'],[counts.PROGRESSING,'progressing'],[counts.ACTIVE_PROCESS,'process active'],[counts.WAITING,'waiting'],[counts.UNVERIFIED,'unverified'],[counts.COMPLETED,'completed']].filter((v,i)=>i===0||v[0]>0).forEach(([n,label])=>{const item=make('span');item.append(make('strong','',number(n)),document.createTextNode(label));summary.append(item);});
  const attention=attentionRows(snapshot).length;$('infra-count').textContent=number(visibleFleetResources(snapshot).length)+' resources'+(attention?' · '+number(attention)+' need attention':'');
}
function renderResourceFleet(panel){
  const term=$('search').value.trim().toLowerCase();let resources=visibleFleetResources(snapshot);
  if(term)resources=resources.filter(r=>[r.tpu_name,r.resource_id,r.zone,r.accelerator,r.assigned_experiment_id,r.reservation?.label,resourceAvailability(r).label].some(v=>String(v||'').toLowerCase().includes(term)));
  resources.sort((a,b)=>({IDLE:0,ACTIVE:1,UNKNOWN:2,PROVISIONING:3,UNAVAILABLE:4}[resourceAvailability(a).state]??5)-({IDLE:0,ACTIVE:1,UNKNOWN:2,PROVISIONING:3,UNAVAILABLE:4}[resourceAvailability(b).state]??5));
  if(!resources.length){panel.append(make('p','empty',term?'No matching items.':'No TPU resources recorded.'));return}
  const wrap=make('div','table-wrap'),table=make('table'),head=make('thead'),header=make('tr');for(const label of ['TPU / location','Actual activity','Reservation / assignment','Progress','Observation']){const cell=make('th','',label);cell.scope='col';header.append(cell)}head.append(header);table.append(head);const body=make('tbody');
  for(const r of resources.slice(0,visibleRows)){const row=make('tr'),name=make('td');name.append(inspectButton(r),make('div','signal-note',[r.accelerator,r.zone].filter(Boolean).join(' · ')));const state=make('td');state.append(availabilityBadge(r),make('div','signal-note',resourceAvailability(r).reason));const reservation=make('td');reservation.append(make('div','',r.reservation?.label||'No reservation recorded'),make('div','signal-note',r.assigned_experiment_id||'Unassigned'));const progress=make('td');const shard=(snapshot.experiments||[]).flatMap(e=>e.shard_details||[]).find(s=>s.resource_id===r.resource_id&&s.state==='RUNNING');if(shard?.progress&&Number.isFinite(shard.progress.completed))progress.append(make('div','',number(shard.progress.completed)+' / '+number(shard.progress.total)+' '+progressUnit(shard.progress.unit,shard.task_kind)),make('div','signal-note',progressEvidence(shard.progress,shard).label));else progress.append(make('div','signal-note',activity(r.workload_activity).label||'No current counter'));const observed=make('td');observed.append(make('div','',resourceCloudLabel(r)),make('div','signal-note','Devices: '+signalAge(r.availability?.observed_at,r.availability?.freshness)));row.append(name,state,reservation,progress,observed);body.append(row)}table.append(body);wrap.append(table);panel.append(wrap);const pagination=make('div','pagination');pagination.append(make('span','',Math.min(visibleRows,resources.length)+' of '+resources.length+' TPU resources'));if(resources.length>visibleRows){const more=make('button','button','Show 20 more');more.type='button';more.onclick=()=>{visibleRows+=20;renderInfrastructure()};pagination.append(more)}panel.append(pagination);
}
function renderInfrastructure() {
  if(!snapshot||!$('infrastructure').open)return;
  const panel=$('infrastructure-panel');panel.replaceChildren();panel.setAttribute('aria-labelledby','tab-'+currentTab);
  const queues=Object.fromEntries((snapshot.queues||[]).map(q=>[q.name,q]));let headers,rows;
  if(currentTab==='capacity'){
    const live=snapshot.capacity_status;
    if(live&&!$('show-historical-resources').checked){
      headers=['TPU / queued request','Region / type','Recovery action','Cloud status','Last checked'];rows=[];
      if(live.error)panel.append(make('p','empty',live.error));
      (live.requests||[]).forEach(r=>{
        const fresh=!disconnected&&r.freshness==='fresh'&&Number.isFinite(r.observed_at)&&r.observed_at<=Date.now()/1000&&Date.now()/1000-r.observed_at<120;
        rows.push([r.request_name+(r.replacement?' · replacement':''),(r.region||'—')+' / '+(r.accelerator||'—'),r.action+(r.reason?' · '+r.reason:''),(fresh?'':'Last known · ')+r.cloud_state,r.observed_at?date(r.observed_at):'Unknown']);
      });
      panel.append(make('p','table-note','Current requests tracked by capacity recovery. Cloud ACTIVE is capacity state, not workload progress. Show historical entries to inspect old Jobman jobs.'));
    }else{
      headers=['Historical Jobman job','Region / type','Job state','Cloud evidence','Experiment'];rows=[];
      (snapshot.capacity_request_groups||[]).forEach(group=>(group.requests||[]).forEach(r=>rows.push([r.job_id,(group.region||'—')+' / '+(group.accelerator_type||'—'),r.status,disconnected?'Last known · '+(r.cloud_state||'Unknown'):r.cloud_freshness==='fresh'?(r.cloud_state||'Unknown'):'Unverified · '+(r.cloud_state||'Unknown'),r.experiment_id||'Unassigned'])));
    }
  }else if(currentTab==='resources'){
    renderResourceFleet(panel);return;
  }else{headers=['Resource','Experiment','Needs attention'];rows=attentionRows(snapshot);}
  const term=$('search').value.trim().toLowerCase();if(term)rows=rows.filter(row=>row.some(value=>String(value??'').toLowerCase().includes(term)));
  if(!rows.length){panel.append(make('p','empty',term?'No matching items.':currentTab==='attention'?'No infrastructure warnings recorded.':'No items recorded.'));return;}
  const wrap=make('div','table-wrap'), table=make('table'), head=make('thead'), headRow=make('tr');headers.forEach(h=>{const th=make('th','',h);th.scope='col';headRow.append(th);});head.append(headRow);table.append(head);
  const body=make('tbody');rows.slice(0,visibleRows).forEach(values=>{const row=make('tr');values.forEach((value,index)=>row.append(make('td',index===0?'mono':'',value??'—')));body.append(row);});table.append(body);wrap.append(table);panel.append(wrap);
  const pagination=make('div','pagination');pagination.append(make('span','',Math.min(visibleRows,rows.length)+' of '+rows.length+' entries'));if(rows.length>visibleRows){const more=make('button','button','Show 20 more');more.type='button';more.onclick=()=>{visibleRows+=20;renderInfrastructure()};pagination.append(more)}panel.append(pagination);
  const pagination=make('div','pagination');pagination.append(make('span','',number(Math.min(visibleRows,rows.length))+' of '+number(rows.length)+' items'));
  if(rows.length>visibleRows){const more=make('button','button','Show 20 more');more.type='button';more.addEventListener('click',()=>{visibleRows+=20;renderInfrastructure();});pagination.append(more);}panel.append(pagination);
}
function render() { document.body.classList.toggle('disconnected',disconnected);renderTasks();renderInfrastructure();renderAssignments();renderOverview();renderHealth();if(disconnected&&inspectionData&&$('inspector').open)renderInspection(inspectionData); }
function setTab(tab,focus=false) { currentTab=tab;visibleRows=20;document.querySelectorAll('.tab').forEach(button=>{const selected=button.dataset.tab===tab;button.setAttribute('aria-selected',String(selected));button.tabIndex=selected?0:-1;if(selected&&focus)button.focus();});renderInfrastructure(); }
document.querySelectorAll('.tab').forEach(button=>{
  button.addEventListener('click',()=>setTab(button.dataset.tab));
  button.addEventListener('keydown',event=>{const tabs=['capacity','resources','attention'];let index=tabs.indexOf(currentTab);if(event.key==='ArrowRight')index=(index+1)%tabs.length;else if(event.key==='ArrowLeft')index=(index+tabs.length-1)%tabs.length;else if(event.key==='Home')index=0;else if(event.key==='End')index=tabs.length-1;else return;event.preventDefault();setTab(tabs[index],true);});
});
const filterParams=new URLSearchParams(location.search);
for(const [id,key] of [['experiment-status','status'],['experiment-type','type'],['experiment-search','q']]) {
  const control=$(id), value=filterParams.get(key);
  if(value!==null && (control.tagName!=='SELECT'||[...control.options].some(o=>o.value===value)))control.value=value;
  control.addEventListener(control.tagName==='SELECT'?'change':'input',()=>{
    const url=new URL(location.href);
    for(const [field,param] of [['experiment-status','status'],['experiment-type','type'],['experiment-search','q']]) {
      const selected=$(field).value;
      if(!selected||selected==='all')url.searchParams.delete(param);else url.searchParams.set(param,selected);
    }
    history.replaceState(null,'',url);renderTasks();
  });
}
$('clear-filters').addEventListener('click',()=>{
  $('experiment-status').value='all';$('experiment-type').value='all';$('experiment-search').value='';
  $('experiment-status').dispatchEvent(new Event('change'));
});
$('search').addEventListener('input',()=>{visibleRows=20;renderInfrastructure();});
$('infrastructure').addEventListener('toggle',renderInfrastructure);
for(const id of ['infrastructure','assignments'])$(id).querySelector(':scope > summary').addEventListener('click',event=>event.preventDefault());
async function refresh() {
  if(pending)return;pending=true;clearTimeout(timer);$('refresh').disabled=true;
  const controller=new AbortController(), timeout=setTimeout(()=>controller.abort(),8000);
  try{
    const assignmentsRequest=fetch('/api/assignments',{cache:'no-store',credentials:'same-origin',signal:controller.signal}).then(async r=>{if(!r.ok)throw new Error('Assignment API HTTP '+r.status);return r.json()}).catch(error=>({assignment_error:error.message}));
    const response=await fetch('/api/snapshot',{cache:'no-store',credentials:'same-origin',signal:controller.signal});
    const value=await response.json();if(!response.ok)throw new Error(value.error||'HTTP '+response.status);if(!Array.isArray(value.experiments)||!Array.isArray(value.resources))throw new Error('Invalid controller response');
    const assignments=await assignmentsRequest;
    if(assignments.assignment_error){assignmentData=null;$('assignment-message').textContent=assignments.assignment_error+'; assignment controls are unavailable.';}
    else{assignmentData=assignments;}
    snapshot=value;lastSuccess=Date.now()/1000;disconnected=false;$('banner').hidden=true;
    $('connection').className='connection is-connected';$('connection-label').textContent='View connected';
    $('updated').textContent='View synced '+date(lastSuccess)+' · source timestamps shown separately';render();if($('inspector').open&&!$('inspector-refresh').disabled&&!verificationBusy&&$('inspection-follow').checked&&!$('inspector-body').contains(document.activeElement))openInspector(inspectedResource);
  }catch(error){
    disconnected=true;$('connection').className='connection is-disconnected';$('connection-label').textContent='Controller disconnected';
    $('banner').hidden=false;$('banner').textContent='Unable to refresh. '+(lastSuccess?'Showing last known observations from '+date(lastSuccess)+'. No current activity is confirmed. ':'No workload status is available. ')+(error.name==='AbortError'?'The request timed out.':error.message);
    $('updated').textContent=lastSuccess?'Last successful refresh '+date(lastSuccess):'All times UTC · waiting for controller';render();
    if(!snapshot)$('experiments').replaceChildren(make('p','empty','Reconnect to the controller to see experiment status.'));
  }finally{clearTimeout(timeout);pending=false;$('refresh').disabled=false;timer=setTimeout(refresh,5000);}
}
const viewInfo={experiments:['Experiment workspace','Experiments','Follow your experiments from the first step to the final result.'],fleet:['Resource workspace','TPU fleet','See what each TPU is doing, who holds it, and what needs checking.'],assignments:['Allocation workspace','Assign your next experiment','Choose compatible resources, review the plan, then queue an assignment.'],health:['Observation workspace','Trust the signal','See which sources are current and where observations need attention.']};
let currentView='experiments', inspectedResource=null, inspectAbort=null, inspectorGeneration=0, inspectionData=null, verificationBusy=false;
function setView(view,persist=true){
  currentView=viewInfo[view]?view:'experiments';const info=viewInfo[currentView];
  $('page-eyebrow').textContent=info[0];$('page-title').textContent=info[1];$('page-subtitle').textContent=info[2];
  for(const id of ['experiments','experiment-filters','summary'])$(id).hidden=currentView!=='experiments';
  $('infrastructure').hidden=currentView!=='fleet';$('assignments').hidden=currentView!=='assignments';$('health').hidden=currentView!=='health';
  document.querySelectorAll('[data-view]').forEach(button=>{if(button.dataset.view===currentView)button.setAttribute('aria-current','page');else button.removeAttribute('aria-current')});
  if(persist){const url=new URL(location.href);if(currentView==='experiments')url.searchParams.delete('view');else url.searchParams.set('view',currentView);history.replaceState(null,'',url)}
  if(currentView==='fleet')renderInfrastructure();if(currentView==='assignments')renderAssignments(true);if(currentView==='health')renderHealth();
}
function resourceAvailability(r){
  const a=r.availability||{}, now=Date.now()/1000;
  if(disconnected)return {state:'UNKNOWN',label:'Connection lost',reason:'Resource observations are last known. Reconnect before making an assignment.',can_assign:false};
  const observed=a.observed_at,valid=Number.isFinite(observed)&&observed>0&&observed<=now;
  if(['IDLE','ACTIVE'].includes(a.state)&&(!valid||a.freshness!=='fresh'||now-observed>=120))return {...a,state:'UNKNOWN',label:'Needs verification',reason:'The device observation has expired. '+(a.reason||''),can_assign:false};
  if(a.state)return a;
  return {state:'UNKNOWN',label:'Needs verification',reason:'No current all-worker device observation is available.',can_assign:false};
}
function availabilityBadge(r){const a=resourceAvailability(r),b=make('span','availability '+a.state.toLowerCase(),a.label);b.title=a.reason||'';return b;}
function inspectButton(resource){const button=make('button','resource-link mono',resource.tpu_name||resource.resource_id);button.type='button';button.setAttribute('aria-label','Inspect '+(resource.tpu_name||resource.resource_id));button.onclick=()=>openInspector(resource.resource_id);return button;}
function renderOverview(){
  if(!snapshot)return;const resources=visibleFleetResources(snapshot),counts={ACTIVE:0,IDLE:0,UNKNOWN:0,PROVISIONING:0,UNAVAILABLE:0};resources.forEach(r=>{const s=resourceAvailability(r).state;counts[s]=(counts[s]||0)+1});
  const reserved=resources.filter(r=>resourceAvailability(r).state==='IDLE'&&r.reservation?.kind==='CAPACITY_HOLD').length;
  const tiles=[['Workload observed',counts.ACTIVE,'Fresh process or device evidence','#9679c3','fleet',null],['Verified idle devices',counts.IDLE,reserved?reserved+' have capacity reservations':'Fresh checks across all workers','#55a693','assignments','idle'],['Needs verification',counts.UNKNOWN,'Missing, stale or incomplete evidence','#d8ad58','fleet',null],['Provisioning',counts.PROVISIONING,resources.length+' tracked · '+(snapshot.resources||[]).length+' total slots','#79a9cc','fleet',null]];
  const root=$('fleet-summary');root.replaceChildren();for(const [label,n,detail,color,view,scope] of tiles){const item=make('button','metric');item.type='button';item.style.setProperty('--accent',color);item.append(make('span','metric-label',label),make('strong','metric-value',number(n)),make('span','metric-detail',detail));item.onclick=()=>{if(scope)$('assignment-scope').value=scope;setView(view);if(view==='fleet')setTab('resources')};root.append(item)}
}
function signalAge(time,declared,limit=120){if(disconnected)return 'Disconnected';if(!Number.isFinite(time)||time<=0||time>Date.now()/1000)return 'Not observed';return (declared==='fresh'&&Date.now()/1000-time<=limit?'Fresh · ':'Last known · ')+age(time);}
function signalRow(label,value){const row=make('div','signal-row');row.append(make('span','',label),make('strong','',value));return row;}
function renderHealth(){
  if(!snapshot)return;const root=$('health');root.replaceChildren();const resources=visibleFleetResources(snapshot),freshCloud=resources.filter(r=>!disconnected&&!r.cloud_error&&r.cloud_freshness==='fresh'&&Number.isFinite(r.cloud_observed_at)&&r.cloud_observed_at<=Date.now()/1000&&Date.now()/1000-r.cloud_observed_at<120).length;
  const grid=make('div','health-grid'),cloud=make('section','health-card'),workers=make('section','health-card'),dispatch=make('section','health-card'),progress=make('section','health-card');
  cloud.append(make('h3','','Cloud inventory'),signalRow('Fresh exact TPU checks',freshCloud+' / '+resources.length),signalRow('Check errors',String(resources.filter(r=>r.cloud_error).length)),make('p','','Cloud readiness says a TPU exists and is ready. Device availability requires a separate workload check.'));
  const known=resources.filter(r=>['ACTIVE','IDLE'].includes(resourceAvailability(r).state)).length;
  workers.append(make('h3','','Worker and device observations'),signalRow('Fresh activity or idle proof',known+' / '+resources.length),signalRow('Need verification',String(resources.filter(r=>resourceAvailability(r).state==='UNKNOWN').length)),make('p','','Idle requires fresh observations from every worker. Missing workers, failed checks and ownership conflicts keep a TPU unverified.'));
  const d=snapshot.dispatcher||{};dispatch.append(make('h3','','Allocation controller'),signalRow('Last recorded mode',d.mode||'Not observed'),signalRow('Receipt',signalAge(d.observed_at,d.freshness,300)),make('p','',d.reason||d.error||'A connected board can still show stale source data. Each resource keeps the timestamp from its own observation.'));
  const exps=(snapshot.experiments||[]).filter(e=>e.lifecycle!=='COMPLETED'),measured=exps.filter(e=>progressEvidence(e.progress,e).freshness==='fresh').length;
  progress.append(make('h3','','Experiment progress'),signalRow('Fresh counters',measured+' / '+exps.length+' active experiments'),signalRow('Browser connection',disconnected?'Disconnected':'Connected'),make('p','','Progress counters age independently from process checks. Refresh view reads the latest controller records; it does not trigger TPU probes.'));
  const observations=exps.flatMap(e=>e.external_runs||[]).map(r=>r.activity_observer).filter(Boolean),latest=Math.max(0,...observations.map(o=>o.attempted_at||0));
  if(latest)progress.append(signalRow('Automatic worker check',age(latest)),signalRow('Check failures',String(observations.filter(o=>o.error).length)),make('p','','Active workload probes run independently of allocation, with a 30-second pause between passes.'));
  grid.append(cloud,workers,dispatch,progress);root.append(grid);const issues=make('section','health-card health-issues');issues.append(make('h3','','Observations to inspect'));
  const attention=resources.filter(r=>resourceAvailability(r).state==='UNKNOWN'||r.cloud_error||r.mismatch);attention.slice(0,40).forEach(r=>{const row=make('div','signal-row'),details=make('div');details.append(inspectButton(r),make('p','signal-note',r.cloud_error||r.mismatch||resourceAvailability(r).reason));row.append(details,availabilityBadge(r));issues.append(row)});
  for(const error of snapshot.errors||[])issues.append(make('p','inspector-error',typeof error==='string'?error:JSON.stringify(error)));
  if(!attention.length)issues.append(make('p','','No missing or conflicting resource observations recorded.'));if(attention.length>40)issues.append(make('p','',attention.length+' resources need checking. Browse TPU fleet to inspect the full inventory.'));root.append(issues);
}
function inspectionSection(title){const section=make('section','inspector-section');section.append(make('h3','',title));return section;}
function runLinks(urls){const root=make('div');for(const raw of [...new Set(urls||[])]){try{const url=new URL(raw);if(url.protocol!=='https:'||!['wandb.ai','www.wandb.ai'].includes(url.hostname)||url.username||url.password||!/^\/[^/]+\/[^/]+\/runs\/[^/]+\/?$/.test(url.pathname))continue;const a=make('a','run-link','W&B · '+url.pathname.split('/').filter(Boolean).at(-1)+' ↗');a.href=url.href;a.target='_blank';a.rel='noopener noreferrer';root.append(a)}catch{}}return root;}
function renderInspection(data){
  inspectionData=data;const scroll=$('inspector').scrollTop;const root=$('inspector-body');root.replaceChildren();const r=data.resource||{},a=resourceAvailability(r);$('inspector-title').textContent=r.tpu_name||r.resource_id||inspectedResource;const crumb=$('inspector-breadcrumb');crumb.replaceChildren();const back=make('button','resource-link','TPU fleet');back.type='button';back.onclick=()=>{$('inspector').close();setView('fleet')};crumb.append(back,document.createTextNode(' / '+(r.resource_id||inspectedResource)));
  $('inspector-observed').textContent='Snapshot read '+date(data.generated_at)+' · source times below';$('inspector-verify').disabled=verificationBusy||disconnected||!assignmentData;
  const overview=inspectionSection('Activity and assignment');overview.append(availabilityBadge(r),make('p','',a.reason||'No activity evidence recorded.'),signalRow('Topology / location',[r.accelerator,r.zone].filter(Boolean).join(' · ')||'Not recorded'),signalRow('Capacity reservation',r.reservation?.label||r.task_name||'None recorded'),signalRow('Experiment',r.assigned_experiment_id||'Unassigned'),signalRow('Cloud state',resourceCloudLabel(r)),signalRow('Workers observed',number(r.worker_observation?.workers_observed)+' / '+number(r.worker_observation?.workers_expected)),signalRow('Worker evidence',r.worker_observation?.state||'Not recorded'));root.append(overview);
  const freshness=inspectionSection('Observation freshness');for(const f of data.freshness||[])freshness.append(signalRow(f.source,signalAge(f.observed_at,f.freshness,f.max_age_seconds||(f.source==='Dispatcher'?300:120))),make('p','signal-note',f.reason||''));root.append(freshness);
  const runs=inspectionSection('Workload progress');if(!(data.runs||[]).length)runs.append(make('p','inspector-empty','No matching workload run is recorded for this TPU. A capacity reservation does not prove useful work is running.'));
  for(const run of data.runs||[]){
    const historical=run.historical===true,holder=run.kind==='capacity_hold',row=make(historical?'details':'section','inspection-run');
    if(historical)row.append(make('summary','', 'Previous run · '+(run.state||'Recorded')+' · '+(run.run_id||'').slice(0,12)));
    const name=run.experiment_id||run.run_id||'Recorded attempt',expLink=make(run.experiment_id?'button':'strong',run.experiment_id?'resource-link':'',name);
    if(run.experiment_id){expLink.type='button';expLink.onclick=()=>{$('inspector').close();$('experiment-search').value=run.experiment_id;$('experiment-status').value='all';$('experiment-type').value='all';$('experiment-search').dispatchEvent(new Event('input'));setView('experiments')}}
    row.append(expLink,make('p','observed',(holder?'Capacity job ':'Run ')+(run.run_id||'Not recorded')+(run.attempt?' · attempt '+run.attempt:'')),make('p','observed',[run.kind,run.shard_id,run.phase].filter(Boolean).join(' · ')));
    if(!historical)row.append(badge(run.activity));else row.append(make('p','observed','Historical attempt · '+(run.state||'Recorded')));
    if(holder)row.append(make('p','observed','This job reserves capacity. Its status is separate from experiment execution.'));
    else row.append(progressNode(run.progress,run.kind,historical?'Previous attempt':'Observed run',run));
    row.append(runLinks(run.wandb_urls));if(run.processes?.length)row.append(make('p','observed',run.processes.length+' recorded workload processes'));runs.append(row)
  }root.append(runs);
  const links=inspectionSection('Weights & Biases'),linksNode=runLinks(data.wandb_urls);links.append(linksNode);if(!linksNode.childNodes.length)links.append(make('p','inspector-empty','No W&B run link has been recorded for this TPU.'));root.append(links);
  const logs=inspectionSection('Logs');for(const log of data.logs||[]){const item=make('details');item.open=!!log.available;item.append(make('summary','',log.label||log.source||'Workload log'),make('p','observed',[log.source,Number.isFinite(log.worker)?'Worker '+log.worker:null,log.observed_at?'Observed '+date(log.observed_at):null,log.truncated?'Bounded tail':null].filter(Boolean).join(' · ')));if(log.available){const text=log.text||'(No log output captured)',pre=make('pre','log-view',text),filter=make('input');filter.type='search';filter.placeholder='Search captured lines…';filter.setAttribute('aria-label','Search '+(log.label||'log'));filter.className='log-search';filter.oninput=()=>{const term=filter.value.toLowerCase();pre.textContent=term?text.split('\n').filter(line=>line.toLowerCase().includes(term)).join('\n')||'No matching captured lines.':text};item.append(filter);pre.tabIndex=0;pre.setAttribute('aria-label',log.label||'Log output');item.append(pre)}else item.append(make('p','inspector-empty',log.reason||'No log output captured.'));logs.append(item)}if(!(data.logs||[]).length)logs.append(make('p','inspector-empty','No captured logs are available for this TPU.'));root.append(logs);
  if(data.limitations?.length){const notes=inspectionSection('Collection notes');for(const note of data.limitations)notes.append(make('p','observed',note));root.append(notes)}$('inspector').scrollTop=scroll;
}
async function openInspector(resourceId){
  if(!resourceId)return;const inspectUrl=new URL(location.href);inspectUrl.searchParams.set('resource',resourceId);history.replaceState(null,'',inspectUrl);const changed=inspectedResource!==resourceId;inspectedResource=resourceId;if(changed){inspectionData=null;$('inspector-verification').textContent=''}const sequence=++inspectorGeneration;inspectAbort?.abort();inspectAbort=new AbortController();const controller=inspectAbort;
  if(!$('inspector').open)$('inspector').showModal();$('inspector-title').textContent=(snapshot?.resources||[]).find(r=>r.resource_id===resourceId)?.tpu_name||resourceId;
  if(!inspectionData)$('inspector-body').replaceChildren(make('p','inspector-empty','Reading recorded workload evidence…'));$('inspector-refresh').disabled=true;$('inspector-observed').textContent='Reading controller records';
  const timeout=setTimeout(()=>controller.abort(),10000);
  try{const response=await fetch('/api/resources/'+encodeURIComponent(resourceId)+'/inspect',{cache:'no-store',credentials:'same-origin',signal:controller.signal});const data=await response.json();if(!response.ok)throw new Error(data.error||'Inspection HTTP '+response.status);if(sequence!==inspectorGeneration)return;renderInspection(data)}catch(error){if(sequence!==inspectorGeneration)return;inspectionData=null;$('inspector-observed').textContent='Inspection unavailable';$('inspector-body').replaceChildren(make('p','inspector-error',error.name==='AbortError'?'The inspection timed out. Try refreshing the inspection.':error.message))}finally{clearTimeout(timeout);if(sequence===inspectorGeneration)$('inspector-refresh').disabled=false}
}
$('show-historical-resources').onchange=()=>{visibleRows=20;renderTasks();renderInfrastructure();renderOverview();renderHealth()};
$('inspector-close').onclick=()=>$('inspector').close();$('inspector').addEventListener('close',()=>{inspectorGeneration++;inspectAbort?.abort();const url=new URL(location.href);url.searchParams.delete('resource');history.replaceState(null,'',url)});
$('inspector-refresh').onclick=()=>openInspector(inspectedResource);
$('inspector-verify').onclick=async()=>{
  if(verificationBusy||!assignmentData||disconnected)return;
  const resourceId=inspectedResource;verificationBusy=true;const controller=new AbortController(),timeout=setTimeout(()=>controller.abort(),105000);
  $('inspector-verify').disabled=true;$('inspector-verification').textContent='Checking cloud identity and every worker’s processes and TPU devices. This can take up to 90 seconds.';
  try{
    const response=await fetch('/api/resources/'+encodeURIComponent(resourceId)+'/refresh',{method:'POST',credentials:'same-origin',headers:{'Content-Type':'application/json','X-CSRF-Token':assignmentData.csrf_token},body:'{}',signal:controller.signal});
    const data=await response.json();if(!response.ok)throw new Error(data.error||'Verification HTTP '+response.status);
    if(resourceId===inspectedResource&&$('inspector').open){renderInspection(data);$('inspector-verification').textContent=(data.verification?.error?'Verification incomplete. ':'Verification finished. ')+(data.verification?.error||data.verification?.reason||data.resource?.availability?.reason||'Review the evidence below.')}
    await refresh();
  }catch(error){if(resourceId===inspectedResource)$('inspector-verification').textContent=error.name==='AbortError'?'The check timed out. Availability remains unverified; refresh the recorded view for any completed checks.':error.message}
  finally{clearTimeout(timeout);verificationBusy=false;$('inspector-verify').disabled=disconnected||!assignmentData}
};
$('inspector-assign').onclick=()=>{const id=inspectedResource;$('inspector').close();$('assignment-scope').value='all';$('assignment-search').value=id;assignmentSelected.add(id);setView('assignments');$('assignment-bulk').focus()};
document.querySelectorAll('[data-view]').forEach(button=>button.onclick=()=>setView(button.dataset.view));
setView(new URLSearchParams(location.search).get('view')||'experiments',false);setTab('resources');

$('refresh').addEventListener('click',refresh);
document.addEventListener('visibilitychange',()=>{if(!document.hidden){render();refresh();}});
refresh().then(()=>{const resource=new URLSearchParams(location.search).get('resource');if(resource)openInspector(resource)});
</script>
</body>
</html>'''
