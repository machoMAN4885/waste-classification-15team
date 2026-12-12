const $ = (id) => document.getElementById(id);
const LETTER = ["O", "R"];
const FULL = ["O (유기성)", "R (재활용)"];

async function loadGallery() {
  const items = await (await fetch("/api/gallery")).json();
  const g = $("gallery");
  g.innerHTML = "";
  items.forEach((it, k) => {
    const img = document.createElement("img");
    img.src = `/img/test/${it.id}`;
    img.title = `test #${it.id} · 정답 ${LETTER[it.true]}`;
    img.onclick = () => selectTest(it.id, img);
    g.appendChild(img);
    if (k === 0) selectTest(it.id, img);
  });
}

async function selectTest(id, el) {
  document.querySelectorAll(".gallery img").forEach((i) => i.classList.remove("sel"));
  if (el) el.classList.add("sel");
  $("preview").src = `/img/test/${id}`;
  const data = await (await fetch(`/api/predict/test/${id}`)).json();
  render(data);
}

async function predictUpload(file) {
  const fd = new FormData();
  fd.append("file", file);
  const data = await (await fetch("/api/predict", { method: "POST", body: fd })).json();
  if (data.error) { alert(data.error); return; }
  document.querySelectorAll(".gallery img").forEach((i) => i.classList.remove("sel"));
  $("preview").src = URL.createObjectURL(file);
  render(data);
}

function answerHTML(d) {
  const L = LETTER[d.label];
  const bars = d.class_probs.map((p, i) => `
    <div class="bar-row">
      <span>${FULL[i]}</span>
      <div class="bar-track"><div class="bar-fill ${LETTER[i]}" style="width:${(p * 100).toFixed(1)}%"></div></div>
      <span class="bar-val">${(p * 100).toFixed(1)}%</span>
    </div>`).join("");
  return `<div><span class="badge ${L}">${L}</span><span class="conf">확신도 ${(d.conf * 100).toFixed(1)}%</span></div>
          <div class="bars">${bars}</div>`;
}

function distSVG(d) {
  const W = 420, H = 150, base = 128, bw = 16, gap = 5;
  let bars = "";
  d.subclass_probs.forEach((p, i) => {
    const h = p * 120;
    const x = i * (bw + gap) + 2;
    const cls = i < 10 ? "O" : "R";
    const fill = cls === "O" ? "#2563eb" : "#6b7280";
    bars += `<rect x="${x}" y="${base - h}" width="${bw}" height="${h}" rx="2" fill="${fill}">
             <title>${cls} sub${i % 10}: ${(p * 100).toFixed(1)}%</title></rect>`;
  });
  return `<svg viewBox="0 0 ${W} ${H}">
    <line x1="0" y1="${base}" x2="${W}" y2="${base}" stroke="#e5e7eb" stroke-width="1"/>
    <line x1="210" y1="6" x2="210" y2="${base}" stroke="#e5e7eb" stroke-width="1" stroke-dasharray="3 3"/>
    ${bars}
    <text x="50" y="144" font-size="11" fill="#6b7280" text-anchor="middle">O sub0–9</text>
    <text x="315" y="144" font-size="11" fill="#6b7280" text-anchor="middle">R sub0–9</text>
  </svg>
  <div class="legend"><span><i class="dot O"></i>O subclass</span><span><i class="dot R"></i>R subclass</span>
  <span>막대 = 확률 (hover 시 %)</span></div>`;
}

function distCompact(d, label) {
  const W = 420, H = 56, base = 46, bw = 16, gap = 5;
  let bars = "";
  d.subclass_probs.forEach((p, i) => {
    const h = p * 44;
    const x = i * (bw + gap) + 2;
    const fill = i < 10 ? "#2563eb" : "#6b7280";
    bars += `<rect x="${x}" y="${base - h}" width="${bw}" height="${h}" rx="1.5" fill="${fill}"><title>${i < 10 ? "O" : "R"} sub${i % 10}: ${(p * 100).toFixed(1)}%</title></rect>`;
  });
  return `<div class="cmp-row"><span>${label}</span>
    <svg viewBox="0 0 ${W} ${H}"><line x1="0" y1="${base}" x2="${W}" y2="${base}" stroke="#e5e7eb"/>
    <line x1="210" y1="4" x2="210" y2="${base}" stroke="#e5e7eb" stroke-dasharray="3 3"/>${bars}</svg></div>`;
}

function render(data) {
  $("source").textContent = data.source;
  $("truth").textContent = data.true == null ? "정답 라벨 없음 (업로드)" : `정답: ${FULL[data.true]}`;
  const ag = $("agree");
  ag.textContent = data.agree ? "teacher · student 일치" : "teacher · student 불일치";
  ag.className = "agree " + (data.agree ? "ok" : "no");
  $("t-answer").innerHTML = answerHTML(data.teacher);
  $("s-answer").innerHTML = answerHTML(data.student);
  $("b-answer").innerHTML = answerHTML(data.baseline);
  $("t-dist").innerHTML = distSVG(data.teacher);
  $("s-dist").innerHTML = distSVG(data.student);
  $("b-dist").innerHTML = distSVG(data.baseline);
  $("cmp").innerHTML = distCompact(data.teacher, "teacher") +
                       distCompact(data.student, "student KD") +
                       distCompact(data.baseline, "baseline A20");
}

const drop = $("drop"), file = $("file");
drop.onclick = () => file.click();
file.onchange = () => file.files[0] && predictUpload(file.files[0]);
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => {
  e.preventDefault(); drop.classList.remove("over");
  const f = e.dataTransfer.files[0];
  if (f && f.type.startsWith("image/")) predictUpload(f);
};

loadGallery();
