/* Cached scores only. Reproduce them offline with scripts/planet_check.py. */
function planetLab(stations) {
  "use strict";
  const el=id=>document.getElementById(id);
  const inputs=["stationChoice","orbitSource","planetAnnual","planetMonthly"];
  const rows=[
    ["three","Sun, Earth, Moon"],
    ["planets","+ Seven planets"],
    ["earth","+ Earth’s bulge"],
    ["gr","+ Relativity"],
    ["full","+ Moon’s rotating shape"],
    ["reduced","Simplified to 24 pairs"],
    ["reference","Published orbit"]
  ].map(([key,name])=>{
    const row=el("planetScores").insertRow(),label=document.createElement("th");
    label.scope="row";
    label.textContent=name;
    row.dataset.model=key;
    row.append(label);
    return {key,label,median:row.insertCell(),p95:row.insertCell()};
  });
  function gap(m) {
    if (m<.001) return (1000*m).toFixed(2)+" mm";
    return m<1 ? (m*100).toFixed(2)+" cm" : m.toFixed(2)+" m";
  }
  function display() {
    const site=el("stationChoice").value;
    const source=el("orbitSource").value;
    const rule=el("planetAnnual").checked ? "annual" : "monthly";
    const station=stations[source][rule][site];
    const title=el("orbitSource").selectedOptions[0].textContent;
    el("stationTitle").textContent=site+" · "+station.count+" readings on "+station.dates+" dates";
    for (const row of rows) {
      if (row.key==="reference") row.label.textContent=title;
      const d=station.misses[row.key];
      row.median.textContent=d.median.toFixed(3)+" m";
      row.p95.textContent=d.p95.toFixed(3)+" m";
    }
    el("pairResult").textContent="The largest range change from 45 to 24 pairs was about "+
      gap(station.shortcutGap.maximum)+".";
    el("maxRange").textContent=gap(station.rangeGap.maximum);
    el("maxSpace").textContent=gap(station.positionGap.maximum);
    el("gapScope").textContent="Both gaps compare the 24-pair forecast with "+title+
      " at the "+station.count+" laser launch times. The table compares all models with measured ranges.";
  }
  for (const id of inputs) el(id).addEventListener("change",display);
  display();
}
