/* All experiments share a clock. Stop requesting frames while offscreen,
 * cap playback at 30 frames per second and respect reduced motion. */
function playback({stage, seek, play, jump, output, reduced, speed, paint, label}) {
  const start=Number(seek.min);
  let end=Number(seek.max);
  let time=Number(seek.value);
  let playing=false, visible=false, request=0, last=0;

  function draw() {
    seek.value=String(time);
    seek.style.setProperty("--at",100*(time-start)/(end-start)+"%");
    const value=Math.abs(time)<.0005 ? "0.000" :
      (time<0 ? "−" : "+")+Math.abs(time).toFixed(3);
    output.textContent="t "+value;
    seek.setAttribute("aria-valuetext","Time "+value);
    paint(time);
  }

  function tick(now) {
    request=0;
    if (!playing || !visible || document.hidden) return;
    if (!last) last=now;
    if (now-last >= 1000/30-1) {
      time=Math.min(end,time+Math.min(now-last,120)*.001*speed());
      last=now;
      draw();
    }
    if (time>=end) setPlaying(false);
    else request=requestAnimationFrame(tick);
  }

  function refresh() {
    cancelAnimationFrame(request);
    request=last=0;
    if (playing && visible && !document.hidden) request=requestAnimationFrame(tick);
  }

  function setPlaying(enabled) {
    if (enabled && time>=end) time=start;
    playing=enabled;
    play.classList.toggle("playing",enabled);
    play.title=(enabled ? "Pause " : "Play ")+label;
    play.setAttribute("aria-label",play.title);
    if (!play.querySelector("svg")) play.textContent=play.title;
    refresh();
  }

  function scrub(t) {
    setPlaying(false);
    time=t;
    draw();
  }

  function replay() {
    scrub(start);
    setPlaying(true);
  }

  play.addEventListener("click",()=>setPlaying(!playing));
  jump?.addEventListener("click",()=>scrub(0));
  seek.addEventListener("input",()=>scrub(Number(seek.value)));
  new IntersectionObserver(([entry])=>{
    visible=entry.isIntersecting;
    refresh();
  }).observe(stage);
  document.addEventListener("visibilitychange",refresh);
  reduced.addEventListener("change",()=>{if(reduced.matches)setPlaying(false);});
  window.addEventListener("pagehide",()=>cancelAnimationFrame(request));
  window.addEventListener("pageshow",refresh);
  function duration(value) {
    end=value;
    seek.max=String(end);
    scrub(0);
  }
  return {draw, setPlaying, scrub, replay, duration, start, get end(){return end;}, finished:()=>time===end};
}
