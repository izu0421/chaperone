/* chaperone structure viewer
 *
 * One declarative 3Dmol viewer, driven from data- attributes so a page adds a
 * structure by writing HTML rather than another copy of this file. Interaction
 * follows github.com/izu0421/thy_tf_dna: drag to rotate, scroll to zoom, hover to
 * name a residue, spin and recentre buttons, and paired viewers sharing one camera
 * so two structures can be compared without hand-matching the angle.
 *
 * MARKUP
 *   <div class="shell" data-viewer>
 *     <div class="duo">                          (or class="solo")
 *       <div class="pane"
 *            data-src="structures/mrgprf_2to1.pdb"
 *            data-badge="2:1 assembly"
 *            data-chains='{"R":{"label":"MRGPRF","colour":"--rec"},
 *                          "V":{"label":"VEGF-C","colour":"--lig"}}'
 *            data-highlight='{"chain":"V","resi":[105,106],"colour":"--contact",
 *                             "label":"216-227 tail"}'>
 *       </div>
 *     </div>
 *     <div class="ctrls">...</div>
 *   </div>
 *
 * Buttons are found by data-a (spin / reset) and data-v (a named style), and are
 * optional; a shell with no control bar still rotates by drag.
 *
 * data-sync ON THE SHELL puts every pane under one camera, so two structures can be
 * compared without hand-matching the angle. Declare it ONLY when the panes are in the
 * same coordinate frame. On unrelated structures a forced camera is worse than no
 * camera: the pane whose structure is larger or centred elsewhere is clipped off its
 * own canvas, and the reader sees a framing accident as a result. Without it each pane
 * keeps the framing zoomTo gave it and turns on its own.
 *
 * WHY THE SELECTION AUDIT AT THE END. 3Dmol accepts a style silently and draws
 * nothing when the selection matches no atom -- a chain letter that does not exist, a
 * resi list on the wrong chain. The viewer then shows an empty black box that looks
 * like a styling choice. Each pane therefore asks the model how many atoms each of its
 * declared chains and its highlight actually matched, records the counts on the element
 * as data-drew, and shows a visible failure if a declared selection came back empty.
 * Counting pixels instead does NOT work: a canvas created without preserveDrawingBuffer
 * reads back as all-zero once the frame is composited, so that test fails every time,
 * including on viewers that are drawing perfectly.
 *
 * AND MATCHING ATOMS IS NOT ENOUGH. A style can match every atom it asked for and still
 * build no geometry. `cartoon` and `stick` both need a full backbone: on a CA-only chain
 * -- an ensemble trace, a coarse model -- they draw nothing at all, with no warning, and
 * the pane looks fine because its other chains drew. Each chain is therefore asked
 * whether it has a backbone, a CA-only one is drawn as cartoon style:'trace' whatever the
 * markup asked for, and the audit records the vertex count the pane actually built.
 */
(function () {
  "use strict";

  var css = function (n) {
    return n && n.charAt(0) === "-"
      ? getComputedStyle(document.documentElement).getPropertyValue(n).trim()
      : n;
  };
  var AA = function (n) { return n.charAt(0) + n.slice(1).toLowerCase(); };
  // Vertices actually built under a viewer's model group. 3Dmol merges geometry per
  // style pass, so this is a per-pane total, not a per-chain one.
  var verts = function (V) {
    var total = 0;
    (function walk(o, d) {
      if (!o || d > 6) return;
      if (o.geometry && o.geometry.geometryGroups) {
        o.geometry.geometryGroups.forEach(function (g) { total += g.vertices || 0; });
      }
      (o.children || []).forEach(function (c) { walk(c, d + 1); });
    })(V.modelGroup, 0);
    return total;
  };
  var json = function (el, key, dflt) {
    var raw = el.getAttribute(key);
    if (!raw) return dflt;
    try { return JSON.parse(raw); }
    catch (e) { console.error("structure-viewer: bad " + key + " on", el, e); return dflt; }
  };

  function setupShell(shell) {
    var panes = [].slice.call(shell.querySelectorAll(".pane"));
    if (!panes.length) return;
    var sync = shell.hasAttribute("data-sync");
    if (typeof $3Dmol === "undefined") {
      panes.forEach(function (p) { note(p, "3D library unavailable", true); });
      return;
    }

    var state = {
      view: shell.getAttribute("data-view") || "complex",
      spin: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
      last: null,
      ready: []
    };
    var spinBtn = shell.querySelector('button[data-a="spin"]');
    if (spinBtn) spinBtn.setAttribute("aria-pressed", String(state.spin));

    panes.forEach(function (pane) { build(pane); });

    function note(pane, text, fail) {
      var n = pane.querySelector(".vpnote");
      if (!n) {
        var vp = pane.querySelector(".vp") || pane;
        n = document.createElement("div");
        n.className = "vpnote";
        vp.appendChild(n);
      }
      n.textContent = text;
      n.style.display = "";
      n.className = "vpnote" + (fail ? " fail" : "");
    }
    function clearNote(pane) {
      var n = pane.querySelector(".vpnote");
      // Blank the text as well as hiding it: a hidden element that still reads
      // "loading structure" makes every later check of the page ambiguous.
      if (n) { n.style.display = "none"; n.textContent = ""; }
    }

    function build(pane) {
      var vp = pane.querySelector(".vp");
      if (!vp) { vp = document.createElement("div"); vp.className = "vp"; pane.appendChild(vp); }
      if (!pane.querySelector(".vpnote")) note(pane, "loading structure");

      var badge = pane.getAttribute("data-badge");
      if (badge) {
        var b = pane.querySelector(".badge");
        if (!b) { b = document.createElement("div"); b.className = "badge"; vp.appendChild(b); }
        b.innerHTML = "<b>" + badge + "</b>" +
          (pane.getAttribute("data-sub") ? " <span>· " + pane.getAttribute("data-sub") + "</span>" : "");
      }

      var src = pane.getAttribute("data-src");
      if (!src) { note(pane, "no structure given", true); return; }

      fetch(src)
        .then(function (r) { if (!r.ok) throw new Error(r.status + " on " + src); return r.text(); })
        .then(function (txt) { draw(pane, vp, txt, src); })
        .catch(function (e) {
          console.error("structure-viewer:", e);
          note(pane, "structure unavailable", true);
        });
    }

    function draw(pane, vp, txt, src) {
      var V = $3Dmol.createViewer(vp, { backgroundAlpha: 0, antialias: true });
      var fmt = /\.cif($|\?)/.test(src) ? "cif" : "pdb";
      var model = V.addModel(txt, fmt);
      var mid = model.getID ? model.getID() : 0;

      var chains = json(pane, "data-chains", {});
      var hi = json(pane, "data-highlight", null);
      var labels = {};
      Object.keys(chains).forEach(function (c) { labels[c] = chains[c].label || c; });

      // Hover naming. Done before styling so it survives every style switch.
      V.setHoverable({ model: mid }, true,
        function (a, v) {
          if (a.__lab) return;
          var who = labels[a.chain] || ("chain " + a.chain);
          var extra = (hi && a.chain === hi.chain && hi.resi && hi.resi.indexOf(a.resi) >= 0)
            ? " · " + (hi.label || "highlighted") : "";
          a.__lab = v.addLabel(who + " " + AA(a.resn) + a.resi + extra, {
            position: a, fontSize: 12, font: "Arial",
            backgroundColor: css("--ink"), backgroundOpacity: 0.92,
            fontColor: css("--surface"), borderThickness: 0,
            inFront: true, alignment: "bottomCenter"
          });
          v.render();
        },
        function (a, v) { if (a.__lab) { v.removeLabel(a.__lab); delete a.__lab; v.render(); } });

      // A chain with CA atoms and no carbonyl O is a trace, not a foldable backbone.
      // cartoon and stick both come back empty on one; cartoon style:'trace' does not.
      var caOnly = {};
      Object.keys(chains).forEach(function (c) {
        var has = function (name) {
          try { return V.selectedAtoms({ model: mid, chain: c, atom: name }).length; }
          catch (e) { return 0; }
        };
        caOnly[c] = has("CA") > 0 && has("O") === 0;
        if (caOnly[c] && chains[c].kind && chains[c].kind !== "trace") {
          console.warn("structure-viewer: chain " + c + " is CA-only; drawing it as a "
                       + "trace instead of '" + chains[c].kind + "'");
        }
      });

      function style() {
        V.removeAllSurfaces(); V.setStyle({ model: mid }, {});
        var surf = state.view === "surface";
        Object.keys(chains).forEach(function (c) {
          var col = css(chains[c].colour || "--inert");
          var sel = { model: mid, chain: c };
          if (caOnly[c] || chains[c].kind === "trace") {
            V.setStyle(sel, { cartoon: { color: col, style: "trace",
                                         thickness: 0.22, opacity: 0.9 } });
          } else if (chains[c].kind === "peptide" || chains[c].kind === "stick") {
            V.setStyle(sel, { stick: { color: col, radius: 0.22 },
                              cartoon: { color: col, thickness: 0.35 } });
          } else {
            V.setStyle(sel, { cartoon: { color: col, thickness: surf ? 0.3 : 0.42 } });
          }
          // A molecular surface over a CA-only chain is an invented envelope. Skip it.
          if (surf && !caOnly[c] && chains[c].kind !== "peptide" && chains[c].kind !== "trace") {
            V.addSurface($3Dmol.SurfaceType.MS, { color: col, opacity: 0.78 }, sel, sel);
          }
        });
        if (hi) {
          // resi must be a list of numbers on ONE chain; an array handed to `model`
          // instead is not a selection and takes the renderer down.
          var hsel = { model: mid, chain: hi.chain };
          if (hi.resi && hi.resi.length) hsel.resi = hi.resi;
          V.setStyle(hsel, { cartoon: { color: css(hi.colour || "--contact"), thickness: 0.55 },
                             stick: { color: css(hi.colour || "--contact"), radius: 0.2 } });
        }
        V.render();
      }

      style();
      var zoom = json(pane, "data-zoom", null);
      if (zoom) { zoom.model = mid; try { V.zoomTo(zoom); } catch (e) { V.zoomTo(); } }
      else V.zoomTo();
      V.render();
      clearNote(pane);
      pane.__V = V; pane.__style = style; pane.__zoom = zoom ? zoom : null;
      state.ready.push(pane);
      if (state.ready.length === panes.length) start();
      checkDrew(pane, V, mid, chains, hi);
    }

    /* A style that matched no atom leaves a convincing empty box. Audit the selections. */
    function checkDrew(pane, V, mid, chains, hi) {
      var counts = {}, empty = [];
      var n = function (sel) {
        try { return V.selectedAtoms(sel).length; } catch (e) { return -1; }
      };
      counts.total = n({ model: mid });
      Object.keys(chains).forEach(function (c) {
        counts[c] = n({ model: mid, chain: c });
        if (counts[c] === 0) empty.push("chain " + c);
      });
      if (hi) {
        var hsel = { model: mid, chain: hi.chain };
        if (hi.resi && hi.resi.length) hsel.resi = hi.resi;
        counts.highlight = n(hsel);
        if (counts.highlight === 0) empty.push("highlight on chain " + hi.chain);
      }
      counts.verts = verts(V);
      pane.setAttribute("data-drew", JSON.stringify(counts));
      if (!counts.total) { note(pane, "structure has no atoms", true); return; }
      if (empty.length) {
        note(pane, "matched no atoms: " + empty.join(", "), true);
        console.error("structure-viewer: empty selection(s)", empty, "on", pane);
        return;
      }
      // Every selection matched and the renderer still built nothing.
      if (!counts.verts) {
        note(pane, "nothing rendered", true);
        console.error("structure-viewer: 0 vertices built on", pane);
      }
    }

    function start() {
      var diff = function (u, v) {
        return !v || u.some(function (x, i) { return Math.abs(x - v[i]) > 1e-4; });
      };
      (function tick() {
        var moved = null;
        if (state.spin) {
          // Under one camera only the lead pane may turn, or the panes fight over who
          // moved last. Unsynced, each pane turns about its own centre.
          if (sync) { if (state.ready.length) state.ready[0].__V.rotate(0.32, "y"); }
          else state.ready.forEach(function (p) { p.__V.rotate(0.32, "y"); });
        }
        if (sync && state.ready.length > 1) {
          // Whichever pane the pointer moved last becomes the camera for all of them.
          for (var i = 0; i < state.ready.length; i++) {
            var v = state.ready[i].__V.getView();
            if (diff(v, state.last)) { moved = v; break; }
          }
          if (moved) {
            state.ready.forEach(function (p) { p.__V.setView(moved); });
            state.last = moved;
          }
        }
        requestAnimationFrame(tick);
      })();
    }

    shell.addEventListener("click", function (ev) {
      var btn = ev.target.closest ? ev.target.closest("button") : null;
      if (!btn || !shell.contains(btn)) return;
      var a = btn.getAttribute("data-a"), v = btn.getAttribute("data-v");
      if (a === "spin") {
        state.spin = !state.spin;
        btn.setAttribute("aria-pressed", String(state.spin));
      } else if (a === "reset") {
        state.ready.forEach(function (p) {
          if (p.__zoom) { try { p.__V.zoomTo(p.__zoom); } catch (e) { p.__V.zoomTo(); } }
          else p.__V.zoomTo();
          p.__V.render();
        });
        state.last = null;
      } else if (v) {
        state.view = v;
        shell.querySelectorAll("button[data-v]").forEach(function (o) {
          o.setAttribute("aria-pressed", String(o === btn));
        });
        state.ready.forEach(function (p) { p.__style(); });
      }
    });
  }

  function init() {
    document.querySelectorAll("[data-viewer]").forEach(setupShell);
  }
  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else { init(); }
})();
