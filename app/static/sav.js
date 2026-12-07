/* Mode SAV — rendu partagé par le chat et le vocal.
   Le panneau « Fiche SAV » (événement `fiche`) et la carte du récapitulatif (événement
   `recapitulatif`) sont construits par le serveur ; ici on ne fait que les dessiner. */
(function () {
  const esc = (t) => String(t == null ? "" : t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const css = `
  .sav-panel { border:1px solid rgba(99,102,241,.25); background:rgba(99,102,241,.04); border-radius:1rem; }
  .sav-bar { height:6px; border-radius:999px; background:rgba(0,0,0,.08); overflow:hidden; }
  .sav-bar > i { display:block; height:100%; background:linear-gradient(90deg,#6366f1,#8b5cf6); transition:width .4s ease; }
  .sav-champ { display:flex; gap:.45rem; align-items:baseline; font-size:.78rem; line-height:1.35; padding:.12rem 0; transition:background .6s; }
  .sav-champ .pt { width:.55rem; height:.55rem; border-radius:50%; flex:none; position:relative; top:.05rem; }
  .sav-champ.vide .pt { border:1.5px solid #f59e0b; }
  .sav-champ.vide.fac .pt { border-color:#9ca3af; }
  .sav-champ.dit .pt { background:#10b981; }
  .sav-champ.deduit .pt { background:#f59e0b; }
  .sav-champ.inconnu .pt { background:#9ca3af; }
  .sav-champ .lib { color:#6b7280; flex:none; }
  .sav-champ .val { font-weight:600; word-break:break-word; }
  .sav-champ.nouveau { background:rgba(16,185,129,.18); border-radius:.4rem; }
  .sav-champ.deduit .val { text-decoration:underline dotted; }
  .sav-card { border:1px solid rgba(99,102,241,.35); border-radius:1rem; overflow:hidden; background:rgba(255,255,255,.55); }
  .dark .sav-card { background:rgba(255,255,255,.04); }
  .sav-card header { padding:.7rem 1rem; display:flex; align-items:center; gap:.6rem; flex-wrap:wrap;
     background:linear-gradient(90deg,rgba(99,102,241,.14),rgba(139,92,246,.10)); }
  .sav-card .sec { padding:.55rem 1rem; border-top:1px solid rgba(0,0,0,.06); }
  .dark .sav-card .sec { border-color:rgba(255,255,255,.07); }
  .sav-card .sec h4 { font-size:.65rem; letter-spacing:.08em; text-transform:uppercase; color:#6b7280; font-weight:700; margin-bottom:.2rem; }
  .sav-card .lig { display:flex; gap:.6rem; font-size:.82rem; padding:.1rem 0; }
  .sav-card .lig .l { color:#6b7280; width:9.5rem; flex:none; }
  .sav-card .lig .v { font-weight:600; word-break:break-word; }
  .sav-card .lig.deduit .v { color:#b45309; }
  .sav-card .lig.inconnu .v { color:#6b7280; font-style:italic; font-weight:500; }
  .sav-badge { font-size:.68rem; font-weight:800; padding:.15rem .5rem; border-radius:999px; }
  .sav-p1 { background:#fee2e2; color:#b91c1c; } .sav-p2 { background:#fef3c7; color:#92400e; } .sav-p3 { background:#dbeafe; color:#1e40af; }
  .sav-interne { background:rgba(245,158,11,.10); }
  .sav-btn { display:inline-flex; align-items:center; gap:.4rem; padding:.45rem .9rem; border-radius:.75rem; font-size:.8rem; font-weight:700; transition:transform .1s; }
  .sav-btn:active { transform:scale(.96); }
  .sav-btn.pri { background:#4f46e5; color:#fff; } .sav-btn.pri:hover { background:#4338ca; }
  .sav-btn.sec2 { border:1px solid rgba(99,102,241,.35); color:#4338ca; } .dark .sav-btn.sec2 { color:#a5b4fc; }
  `;
  function style() {
    if (document.getElementById("sav-style")) return;
    const s = document.createElement("style");
    s.id = "sav-style";
    s.textContent = css;
    document.head.appendChild(s);
  }

  let precedent = {};
  /** Dessine le panneau « Fiche SAV » dans `host` (un élément). */
  function panneau(host, f) {
    style();
    if (!host || !f) return;
    const ouvert = host.dataset.ouvert !== "0";
    const pct = f.obligatoires ? Math.round((100 * f.remplis) / f.obligatoires) : 0;
    const parGroupe = {};
    f.champs.forEach((c) => { (parGroupe[c.groupe] = parGroupe[c.groupe] || []).push(c); });
    const groupes = (f.groupes || Object.keys(parGroupe)).filter((g) => parGroupe[g]);
    const corps = groupes.map((g) => `
      <div class="mt-2"><div class="text-[10px] font-bold uppercase tracking-wider text-gray-400">${esc(g)}</div>
      ${parGroupe[g].map((c) => {
        const nouveau = c.etat !== "vide" && precedent[c.cle] !== c.valeur ? " nouveau" : "";
        return `<div class="sav-champ ${c.etat}${c.niveau === "F" ? " fac" : ""}${nouveau}"><span class="pt"></span>
          <span class="lib">${esc(c.libelle)}${c.niveau === "F" ? " <span class='opacity-60'>(facultatif)</span>" : ""}</span>
          ${c.valeur ? `<span class="val">${esc(c.valeur)}</span>` : ""}</div>`;
      }).join("")}</div>`).join("");
    host.innerHTML = `
      <div class="sav-panel px-3.5 py-2.5">
        <button type="button" class="w-full flex items-center gap-2 text-left" onclick="this.closest('[data-sav-host]').dataset.ouvert = (this.closest('[data-sav-host]').dataset.ouvert === '0' ? '1' : '0'); SAV.rafraichir(this.closest('[data-sav-host]'))">
          <i class="ti ti-clipboard-list text-indigo-600 dark:text-indigo-300"></i>
          <span class="text-sm font-bold text-gray-900 dark:text-white">Fiche SAV</span>
          <span class="text-xs text-gray-500">${f.remplis}/${f.obligatoires} obligatoires</span>
          ${f.urgent ? '<span class="sav-badge sav-p1">URGENT</span>' : ""}
          <span class="flex-1"></span><i class="ti ti-chevron-${ouvert ? "up" : "down"} text-gray-400"></i>
        </button>
        <div class="sav-bar mt-2"><i style="width:${pct}%"></i></div>
        <div class="${ouvert ? "" : "hidden"} max-h-40 overflow-y-auto pr-1">${corps}</div>
      </div>`;
    host._derniere = f;
    precedent = {};
    f.champs.forEach((c) => { precedent[c.cle] = c.valeur; });
  }
  function rafraichir(host) { if (host && host._derniere) { const p = precedent; precedent = {}; panneau(host, host._derniere); precedent = p; } }

  /** La carte du récapitulatif, en HTML. `actions` : la carte propose Valider / Corriger / Imprimer. */
  function carte(c, actions) {
    style();
    const validee = c.statut === "validee";
    const sections = c.sections.map((s) => `
      <div class="sec"><h4>${esc(s.titre)}</h4>
      ${s.lignes.map((l) => `<div class="lig ${l.etat}"><span class="l">${esc(l.label)}</span><span class="v">${esc(l.valeur)}${l.etat === "deduit" ? " <span class='text-[10px]'>(à confirmer)</span>" : ""}</span></div>`).join("")}</div>`).join("");
    const manquants = c.manquants && c.manquants.length
      ? `<div class="sec" style="background:rgba(239,68,68,.08)"><h4 style="color:#b91c1c">Il manque encore</h4><div class="text-sm font-semibold">${c.manquants.map(esc).join(" · ")}</div></div>` : "";
    const interne = (c.garantie || (c.alertes && c.alertes.length))
      ? `<div class="sec sav-interne"><h4><i class="ti ti-lock"></i> Pour le SAV (interne, non dit à l'artisan)</h4>
          ${c.garantie ? `<div class="lig"><span class="l">Garantie indicative</span><span class="v">${esc(c.garantie)}</span></div>` : ""}
          ${(c.alertes || []).map((a) => `<div class="lig"><span class="l">⚠ Alerte</span><span class="v" style="font-weight:500">${esc(a)}</span></div>`).join("")}</div>` : "";
    const boutons = validee
      ? `<div class="sec flex flex-wrap gap-2 items-center"><span class="text-emerald-600 dark:text-emerald-400 font-bold text-sm"><i class="ti ti-circle-check"></i> Enregistré sous le numéro ${esc(c.numero)}</span>
         <span class="flex-1"></span><button type="button" class="sav-btn sec2" onclick="SAV.imprimer(this)"><i class="ti ti-printer"></i> Imprimer</button></div>`
      : (actions ? `<div class="sec flex flex-wrap gap-2">
          <button type="button" class="sav-btn pri" onclick="savValider()" ${c.manquants && c.manquants.length ? "disabled style='opacity:.4'" : ""}><i class="ti ti-check"></i> Valider</button>
          <button type="button" class="sav-btn sec2" onclick="savCorriger()"><i class="ti ti-pencil"></i> Corriger</button>
          <span class="flex-1"></span>
          <button type="button" class="sav-btn sec2" onclick="SAV.imprimer(this)"><i class="ti ti-printer"></i></button></div>` : "");
    return `<div class="sav-card my-3" data-sav-card>
      <header>
        <i class="ti ti-tool text-indigo-600 dark:text-indigo-300 text-lg"></i>
        <div class="min-w-0"><div class="font-extrabold text-sm text-gray-900 dark:text-white">Fiche SAV — ${validee ? esc(c.numero) : "brouillon"}</div>
        <div class="text-xs text-gray-600 dark:text-gray-300">${esc(c.titre)}</div></div>
        <span class="flex-1"></span>
        <span class="sav-badge sav-${c.priorite.toLowerCase()}">${esc(c.priorite)}</span>
        <span class="text-xs font-semibold text-gray-700 dark:text-gray-200">${esc(c.service)} · rappel ${esc(c.rappel)}</span>
      </header>${sections}${manquants}${interne}${boutons}</div>`;
  }

  function imprimer(btn) {
    const el = btn.closest("[data-sav-card]");
    if (!el) return;
    const w = window.open("", "_blank", "width=800,height=900");
    if (!w) return;
    w.document.write(`<!doctype html><meta charset="utf-8"><title>Fiche SAV</title><style>${css}
      body{font-family:system-ui,sans-serif;padding:20px;color:#111} .sav-card{background:#fff} button{display:none}</style>${el.outerHTML}`);
    w.document.close();
    setTimeout(() => w.print(), 300);
  }

  window.SAV = { panneau, rafraichir, carte, imprimer, esc };
})();
