/* EgoIDK mascot: a small robot (the figures' robot icon: a head with two floating hands) that says the page's main lines. The TL;DR and
 * the section intros become its speech bubbles; it drops in and waves at the TL;DR, then, as the page scrolls, hops
 * to stand next to the bubble being read and "talks" (a little bounce, its antenna light blinking).
 *
 * Self-contained: it brings its own SVG and CSS, and only restyles the existing paragraphs, so their text stays in
 * the page. To remove it, delete the <script src="static/js/mascot.js"> line from index.html (and this file): the
 * paragraphs are then plain text again, as without it.
 *
 * Off on narrow screens (no mascot, plain paragraphs); with "reduce motion" it moves without animating.
 */
(function () {
  // what it says, in page order: the TL;DR and each section's intro
  const LINES = [".tldr-line", "section p.lead"];
  const W = 84;                 // px, the mascot's width
  const H = W * 170 / 210;      // its height (viewBox 210 x 170)
  const HEAD_Y = 89 / 170 * H;  // the middle of its head, from its top: level with the bubble's tail
  const GAP = 22;               // px between the mascot and its bubble
  const MIN_WIDTH = 1100;
  const START_DELAY = 1200;     // ms after the page opens before it first appears       // narrower screens: no mascot (it would cover content), plain paragraphs

  const still = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const C = { shell: "#e9eaec", shade: "#d3d5d9", navy: "#0b1d45", stripe: "#16336f", cyan: "#38b6f5",
              blue: "#2f7fe0", eye: "#46c8ff" };

  const svg = `<svg viewBox="-5 0 210 170" aria-hidden="true">
    <defs>
      <clipPath id="egm-sh"><rect x="30" y="34" width="140" height="110" rx="42"/></clipPath>
      <clipPath id="egm-vi"><rect x="44" y="54" width="112" height="70" rx="24"/></clipPath>
    </defs>
    <rect x="96" y="12" width="8" height="22" rx="3" fill="${C.navy}"/>
    <g class="egm-light"><circle cx="100" cy="13" r="10" fill="${C.cyan}"/><path d="M100 3a10 10 0 0 1 0 20z" fill="${C.blue}"/></g>
    <ellipse cx="100" cy="35" rx="20" ry="7" fill="${C.cyan}"/>
    <rect x="17" y="70" width="22" height="42" rx="10" fill="${C.cyan}"/>
    <rect x="161" y="70" width="22" height="42" rx="10" fill="${C.blue}"/>
    <rect x="30" y="34" width="140" height="110" rx="42" fill="${C.shell}"/>
    <rect x="100" y="34" width="80" height="110" fill="${C.shade}" clip-path="url(#egm-sh)"/>
    <rect x="44" y="54" width="112" height="70" rx="24" fill="${C.navy}"/>
    <g clip-path="url(#egm-vi)"><path d="M60 130l60-80h14l-60 80z M86 130l60-80h7l-60 80z" fill="${C.stripe}"/></g>
    <g class="egm-eyes"><rect x="73" y="73" width="17" height="31" rx="8.5" fill="${C.eye}"/>
      <rect x="110" y="73" width="17" height="31" rx="8.5" fill="${C.eye}"/></g>
    <circle cx="50" cy="155" r="13" fill="${C.cyan}"/>
    <g class="egm-hand"><circle cx="150" cy="155" r="13" fill="${C.blue}"/></g>
  </svg>`;

  const css = `
.egm { position: absolute; left: 0; top: 0; width: ${W}px; height: ${H}px; z-index: 30; cursor: pointer;
  will-change: transform; }
.egm svg { display: block; width: 100%; height: 100%; overflow: visible; }
.egm.hidden { display: none; }
.egm.waving .egm-hand { animation: egm-wave 1.7s ease-in-out; }
.egm .egm-eyes { animation: egm-blink 4.5s infinite; transform-box: fill-box; transform-origin: center; }
.egm.talking svg { animation: egm-talk .45s ease-in-out 3; transform-origin: 50% 100%; }
.egm.talking .egm-light { animation: egm-light .45s steps(1) 3; }
/* the right hand rises beside the head, waves side to side twice, and comes back down */
@keyframes egm-wave { 0%, 100% { transform: translate(0, 0); } 22%, 62% { transform: translate(40px, -80px); }
  42%, 82% { transform: translate(52px, -70px); } }
@keyframes egm-blink { 0%, 92%, 100% { transform: scaleY(1); } 95% { transform: scaleY(.1); } }
@keyframes egm-talk { 0%, 100% { transform: translateY(0); } 50% { transform: translateY(-4px) scale(1.02, .98); } }
@keyframes egm-light { 0% { opacity: 1; } 50% { opacity: .35; } }
@media (prefers-reduced-motion: reduce) { .egm .egm-eyes, .egm.waving .egm-hand, .egm.talking svg, .egm.talking .egm-light { animation: none; } }

/* its lines as speech bubbles, moved right to leave room for it on their left */
.egm-on .egm-line { position: relative; left: ${(W + GAP) / 2}px; width: fit-content; max-width: 720px; margin-left: auto; margin-right: auto;
  padding: .95rem 1.35rem 1rem; background: #fff; border: 1px solid #e6e4dd; border-radius: 18px;
  box-shadow: 0 6px 20px rgba(31, 36, 51, .07); text-align: left; }
.egm-on .egm-line::before, .egm-on .egm-line::after { content: ""; position: absolute; top: 50%; border: 11px solid transparent;
  border-left: 0; transform: translateY(-50%); }
.egm-on .egm-line::before { left: -12px; border-right-color: #e6e4dd; }
/* a bubble shows once the mascot has arrived beside it, popping out from its tail; said bubbles stay */
.egm-on .egm-line { opacity: 0; transform: scale(.85); transform-origin: 0 50%;
  transition: opacity .25s ease-out, transform .35s cubic-bezier(.3, .6, .4, 1.35); }
.egm-on .egm-line.said { opacity: 1; transform: none; }
@media (prefers-reduced-motion: reduce) { .egm-on .egm-line { transition: none; } }
/* the TL;DR spans the row of cards below it: the mascot at the cards' left edge, the bubble to their right edge */
.egm-on .tldr-line.egm-line { left: 0; width: auto; max-width: none; margin-left: ${W + GAP}px; margin-right: 0; }
/* the figures' hover tooltips go over the mascot, not under it */
.egm-on .figwrap, .egm-on .res-card { position: relative; z-index: 31; }
.egm-on .egm-line::after { left: -10px; border-right-color: #fff; }`;

  function init() {
    document.head.insertAdjacentHTML("beforeend", `<style>${css}</style>`);
    const m = document.createElement("div");
    m.className = "egm";
    m.title = "Hi!";
    m.innerHTML = svg;
    document.body.appendChild(m);

    let line = -1, x = 0, y = 0, busy = false, started = false, landing = 0;
    const lines = () => [...document.querySelectorAll(LINES.join(", "))];
    lines().forEach(el => el.classList.add("egm-line"));

    function spot(el) {  // the page position (left, top) of the mascot next to the bubble el
      const r = el.getBoundingClientRect();
      return [r.left + scrollX - GAP - W, r.top + scrollY + r.height / 2 - HEAD_Y];
    }
    function place(px, py) { x = px; y = py; m.style.transform = `translate(${px}px, ${py}px)`; }
    function play(cls) {
      m.classList.remove(cls);
      void m.offsetWidth;  // restart the animation
      m.classList.add(cls);
    }
    m.addEventListener("animationend", e => {
      if (e.animationName === "egm-wave") m.classList.remove("waving");
      if (e.animationName === "egm-talk") m.classList.remove("talking");
    });
    m.addEventListener("click", () => play("waving"));

    function current(els) {  // the last bubble that has come up into the window (none yet: -1)
      let k = -1;
      els.forEach((el, i) => {
        const r = el.getBoundingClientRect();
        // the TL;DR as soon as half of it is in view; the others once they reach the upper part of the window
        if (i ? r.top < innerHeight * 0.6 : r.top + r.height / 2 < innerHeight) k = i;
      });
      return k;
    }

    // a bubble is shown once said; the ones it skipped on the way (a fast scroll) show without waiting for it
    function say(els, k) { els.forEach((el, i) => { if (i <= k) el.classList.add("said"); }); }

    function go(k, els) {
      const [nx, ny] = spot(els[k]);
      const first = line < 0;
      line = k;
      m.classList.remove("hidden");
      els.forEach((el, i) => { if (i < k) el.classList.add("said"); });
      if (still) { place(nx, ny); say(els, k); return; }
      busy = true;
      let dur;
      if (first || Math.abs(ny - y) > innerHeight * 1.2) {
        // arrive: drop in from above, squash a little on landing
        dur = 600;
        m.animate([
          { transform: `translate(${nx}px, ${ny - 140}px)`, opacity: 0 },
          { transform: `translate(${nx}px, ${ny}px) scale(1.04, .94)`, opacity: 1, offset: .75 },
          { transform: `translate(${nx}px, ${ny}px)`, opacity: 1 }], { duration: dur, easing: "cubic-bezier(.3,.6,.4,1)" });
      } else {
        // a hop along an arc
        const mid = `translate(${(x + nx) / 2}px, ${Math.min(y, ny) - 90}px)`;
        dur = 650;
        m.animate([{ transform: `translate(${x}px, ${y}px)` }, { transform: mid, offset: .45 },
                       { transform: `translate(${nx}px, ${ny}px) scale(1.04, .94)`, offset: .85 },
                       { transform: `translate(${nx}px, ${ny}px)` }], { duration: dur, easing: "ease-in-out" });
      }
      place(nx, ny);
      // on landing (a timer rather than the animation's finish event, which is not always delivered)
      clearTimeout(landing);
      landing = setTimeout(() => { busy = false; say(els, k); play(first ? "waving" : "talking"); }, dur);
    }

    let ticking = false;
    function update() {
      ticking = false;
      const on = innerWidth >= MIN_WIDTH;
      document.documentElement.classList.toggle("egm-on", on);
      if (!on) { m.classList.add("hidden"); line = -1; return; }
      const els = lines();
      const k = current(els);
      if (k < 0) { m.classList.add("hidden"); line = -1; return; }
      if (line < 0 && !started) return;  // not yet: let the page settle first
      if (k !== line) go(k, els);
      else if (!busy) place(...spot(els[k]));  // keep beside it as the layout moves (reveals, resizes)
    }
    const request = () => { if (!ticking) { ticking = true; requestAnimationFrame(update); } };
    addEventListener("scroll", request, { passive: true });
    addEventListener("resize", request);
    addEventListener("load", request);
    document.fonts && document.fonts.ready.then(request);
    setInterval(request, 500);  // catches layout changes that fire no event (opened details, reveal transitions)
    m.classList.add("hidden");
    setTimeout(() => { started = true; update(); }, START_DELAY);
    update();
  }

  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
