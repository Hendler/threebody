/* Eleven fixed frames, exact integer witnesses read from formal/Camera.lean.
 * The separate six-frame experiment keeps the same two underlying motions.
 */
function cameraExperiment({examples,cap,six,weights,rate}) {
  const buttons = document.getElementById("frameButtons");
  const status = document.getElementById("clockStatus");
  const note = document.getElementById("clockNote");
  const test = document.getElementById("sixFrames");
  const initial = [-2,-1,0,1,2];
  let selected = initial.slice(), decisive = false;
  const label = i => (i>0 ? "+" : i<0 ? "−" : "")+Math.abs(i);
  const columns = Array.from({length:11},(_,index)=>{
    const frame=index-5;
    const button = document.createElement("button");
    button.innerHTML='<span class="frameMarks" aria-hidden="true"><i></i><i></i></span>'+
      '<span class="frameIndex mono">'+label(frame)+'</span>';
    button.addEventListener("click",()=>{
      if (decisive) selected=six.slice();
      decisive=false;
      const at=selected.indexOf(frame);
      if (at>=0) selected.splice(at,1);
      else selected.push(frame);
      selected=selected.slice(-5);
      draw();
    });
    buttons.append(button);
    return button;
  });

  function draw() {
    const frames = decisive ? six : selected;
    const [name,values] = Object.entries(examples).find(([,row])=>
      selected.every(i=>Math.abs(row[i+5])<=cap));
    const score = six.reduce((total,i,j)=>total+weights[j]*values[i+5],0);
    const estimate=score/cap*1e-6*rate**2/12;
    const noise=weights.reduce((sum,c)=>sum+Math.abs(c),0)*1e-6*rate**2/12;
    if (estimate<=noise) throw new Error("The camera examples are inconsistent.");
    status.textContent = decisive ? "6 · Sign guaranteed" :
      selected.length ? selected.length+" · Can match" : "Select frames";
    status.classList.toggle("certain",decisive);
    test.textContent=decisive ? "Back to my frames" : "Use six decisive frames";
    test.setAttribute("aria-pressed",String(decisive));
    columns.forEach((button,index)=>{
      const i=index-5, offset=values[index]/cap, beyond=Math.abs(offset)>1;
      button.setAttribute("aria-pressed",String(frames.includes(i)));
      button.setAttribute("aria-label","Frame "+label(i)+". Offsets "+
        offset.toFixed(5)+" and "+(-offset).toFixed(5)+" microradians."+
        (beyond ? " Outside the band." : " Within the band."));
      button.title="Frame "+label(i)+"  ·  "+offset.toFixed(5)+" / "+(-offset).toFixed(5)+" µrad";
      button.classList.toggle("beyond",beyond);
      button.querySelectorAll("i").forEach((marker,j)=>{
        const v=(j ? -1 : 1)*offset;
        marker.style.top=(beyond ? (v>0 ? 8 : 92) : 50-31*v)+"%";
        marker.textContent=beyond ? (v>0 ? "↑" : "↓") : "";
      });
    });
    note.textContent = "Example "+name+". "+(decisive
      ? "The same two motions now give estimates of ±"+estimate.toFixed(3)+
        " before sensor error. The six weights work for all allowed ±1 trials."
      : selected.length
        ? "All selected offsets lie within the band. An allowed sensor error can move each one to zero."
        : "Pick any five frame numbers, in any order.");
  }

  test.addEventListener("click",()=>{decisive=!decisive;draw();});
  document.getElementById("resetFrames").addEventListener("click",()=>{
    selected=initial.slice();
    decisive=false;
    draw();
  });
  draw();
}
