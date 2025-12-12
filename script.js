/***********************
  Full merged project
  Left: Dataset list + search
  Center: Tic-Tac-Toe (Alpha-Beta) + move scores + options + XO History
  Right: Manual prediction + confidence + breakdown + highlight + manual history
 ***********************/

// ===================== UI Elements =====================
const csvFileInput = document.getElementById('csvFileInput');
const loadBtn = document.getElementById('loadBtn');
const loadStatus = document.getElementById('loadStatus');

const trainBtn = document.getElementById('trainBtn');
const trainStatus = document.getElementById('trainStatus');

const evaluateBtn = document.getElementById('evaluateBtn');
const accuracyResult = document.getElementById('accuracyResult');
const comparisonResult = document.getElementById('comparisonResult');

const tableContainer = document.getElementById('tableContainer');

const datasetListContainer = document.getElementById('datasetListContainer');
const datasetSearch = document.getElementById('datasetSearch');
const datasetCount = document.getElementById('datasetCount');

const difficultyEl = document.getElementById('difficulty');
const evalModeEl = document.getElementById('evalMode');
const newGameBtn = document.getElementById('newGameBtn');
const clearBoardBtn = document.getElementById('clearBoardBtn');
const gameStatusEl = document.getElementById('gameStatus');

const boardEl = document.getElementById('board');
const scoresBoxEl = document.getElementById('scoresBox');

// ✅ XO History (NEW)
const xoHistoryBox = document.getElementById('xoHistoryBox');
const clearXOHistoryBtn = document.getElementById('clearXOHistoryBtn');

const predictBtn = document.getElementById('predictBtn');
const resetManualBtn = document.getElementById('resetManualBtn');
const manualResult = document.getElementById('manualResult');
const confidenceBadge = document.getElementById('confidenceBadge');
const confidenceFill = document.getElementById('confidenceFill');
const breakdownList = document.getElementById('breakdownList');

const historyContainer = document.getElementById('historyContainer');
const historyCount = document.getElementById('historyCount');
const clearHistoryBtn = document.getElementById('clearHistoryBtn');

// ===================== Dataset =====================
let dataset = [];
let manualHistory = [];

// ===================== ML Logistic Regression =====================
let mlTrained = false;
// weights: [bias, w1..w6]
let W = new Array(7).fill(0);

const EPOCHS = 20;
const LR = 0.6;

// ===================== Tic-Tac-Toe Game =====================
let board = Array(9).fill(null);
let human = "X";
let ai = "O";
let turn = "X";
let gameOver = false;

// ✅ XO move history (NEW)
let xoHistory = []; // {moveNo, player, idx, r, c, time}

// ===================== Helpers =====================
function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }

function depthFromDifficulty(diff) {
  if (diff === "easy") return 1;
  if (diff === "normal") return 3;
  return 9;
}

function cloneBoard(b) { return b.slice(); }

function lines() {
  return [
    [0,1,2],[3,4,5],[6,7,8],
    [0,3,6],[1,4,7],[2,5,8],
    [0,4,8],[2,4,6]
  ];
}

function getLegalMoves(b) {
  const moves = [];
  for (let i = 0; i < 9; i++) if (b[i] === null) moves.push(i);
  return moves;
}

function checkWinner(b) {
  for (const [a,c,d] of lines()) {
    if (b[a] && b[a] === b[c] && b[a] === b[d]) return b[a];
  }
  if (b.every(x => x !== null)) return "draw";
  return null;
}

function applyMove(b, idx, player) {
  const nb = cloneBoard(b);
  nb[idx] = player;
  return nb;
}

function idxToRC(i) { return { r: Math.floor(i/3), c: i%3 }; }

// ===================== XO History UI (NEW) =====================
function renderXOHistory() {
  xoHistoryBox.innerHTML = '';
  if (!xoHistory.length) {
    xoHistoryBox.innerHTML = `<div class="hint">No moves yet.</div>`;
    return;
  }

  xoHistory.slice().reverse().forEach(item => {
    const row = document.createElement('div');
    row.className = 'scoreRow';

    const left = document.createElement('div');
    left.textContent = `#${item.moveNo} ${item.player} -> (${item.r},${item.c}) idx ${item.idx}`;

    const right = document.createElement('div');
    const b = document.createElement('span');
    b.className = 'badgeSmall';
    b.textContent = item.time;

    right.appendChild(b);
    row.appendChild(left);
    row.appendChild(right);

    xoHistoryBox.appendChild(row);
  });
}

function addXOHistory(player, idx) {
  const { r, c } = idxToRC(idx);
  xoHistory.push({
    moveNo: xoHistory.length + 1,
    player,
    idx,
    r,
    c,
    time: new Date().toLocaleTimeString()
  });
  renderXOHistory();
}

function resetXOHistory() {
  xoHistory = [];
  renderXOHistory();
}

// ===================== Features from Board =====================
function countMarks(b, mark) { return b.filter(x => x === mark).length; }

function almostWinCount(b, mark) {
  let c = 0;
  for (const line of lines()) {
    const vals = line.map(i => b[i]);
    const m = vals.filter(v => v === mark).length;
    const e = vals.filter(v => v === null).length;
    if (m === 2 && e === 1) c++;
  }
  return c;
}

function xCenter(b) { return b[4] === "X" ? 1 : 0; }

function xCorners(b) {
  const corners = [0,2,6,8];
  let c = 0;
  for (const i of corners) if (b[i] === "X") c++;
  return c;
}

function normalizedFeaturesFromBoard(b) {
  const f1 = countMarks(b, "X") / 9;
  const f2 = countMarks(b, "O") / 9;
  const f3 = almostWinCount(b, "X") / 2;
  const f4 = almostWinCount(b, "O") / 2;
  const f5 = xCenter(b);
  const f6 = xCorners(b) / 4;
  return [f1, f2, f3, f4, f5, f6];
}

// ===================== Classical Heuristic (X perspective) =====================
function heuristicEval_XPerspective(b) {
  const xA = almostWinCount(b, "X");
  const oA = almostWinCount(b, "O");
  const xC = xCenter(b);
  const xCor = xCorners(b);
  const xCnt = countMarks(b, "X");
  const oCnt = countMarks(b, "O");

  let s = 0;
  s += 6 * (xA - oA);
  s += 2 * xC;
  s += 1 * xCor;
  s += 0.5 * (xCnt - oCnt);

  s = clamp(s, -12, 12);
  return s / 12;
}

// ===================== ML Evaluation =====================
function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

function mlPredictProbXWinFromBoard(b) {
  const x = normalizedFeaturesFromBoard(b);
  let z = W[0];
  for (let i = 0; i < 6; i++) z += W[i+1] * x[i];
  return sigmoid(z);
}

function mlEval_XPerspective(b) {
  const p = mlPredictProbXWinFromBoard(b);
  return (2*p - 1);
}

// score from AI perspective
function evalForAI(b) {
  const mode = evalModeEl.value;
  let sX = 0;

  if (mode === "heuristic") {
    sX = heuristicEval_XPerspective(b);
  } else {
    if (!mlTrained) sX = heuristicEval_XPerspective(b);
    else sX = mlEval_XPerspective(b);
  }

  return (ai === "X") ? sX : -sX;
}

// ===================== Alpha-Beta =====================
function alphaBeta(b, depth, alpha, beta, maximizing) {
  const winner = checkWinner(b);
  if (winner) {
    if (winner === "draw") return { score: 0 };
    if (winner === ai) return { score: 100 };
    return { score: -100 };
  }

  if (depth === 0) return { score: evalForAI(b) * 10 };

  const legal = getLegalMoves(b);

  if (maximizing) {
    let bestScore = -Infinity;
    let bestMove = legal[0];
    for (const mv of legal) {
      const nb = applyMove(b, mv, ai);
      const res = alphaBeta(nb, depth-1, alpha, beta, false);
      if (res.score > bestScore) { bestScore = res.score; bestMove = mv; }
      alpha = Math.max(alpha, bestScore);
      if (beta <= alpha) break;
    }
    return { score: bestScore, move: bestMove };
  } else {
    let bestScore = Infinity;
    let bestMove = legal[0];
    for (const mv of legal) {
      const nb = applyMove(b, mv, human);
      const res = alphaBeta(nb, depth-1, alpha, beta, true);
      if (res.score < bestScore) { bestScore = res.score; bestMove = mv; }
      beta = Math.min(beta, bestScore);
      if (beta <= alpha) break;
    }
    return { score: bestScore, move: bestMove };
  }
}

function scoreAllAIMoves(b, depth) {
  const legal = getLegalMoves(b);
  const arr = [];
  for (const mv of legal) {
    const nb = applyMove(b, mv, ai);
    const res = alphaBeta(nb, depth-1, -Infinity, Infinity, false);
    arr.push({ move: mv, score: res.score });
  }
  arr.sort((a,c) => c.score - a.score);
  return arr;
}

// ===================== Game UI =====================
function setGameStatus(msg) { gameStatusEl.textContent = msg; }

function renderScoresPanel(moveScores) {
  scoresBoxEl.innerHTML = "";
  if (!moveScores || !moveScores.length) {
    scoresBoxEl.innerHTML = `<div class="hint">No scores to show.</div>`;
    return;
  }
  const best = moveScores[0].move;
  moveScores.forEach(x => {
    const { r,c } = idxToRC(x.move);
    const row = document.createElement("div");
    row.className = "scoreRow";

    const left = document.createElement("div");
    left.textContent = `Move (${r},${c}) idx ${x.move}`;

    const right = document.createElement("div");
    const b = document.createElement("span");
    b.className = "badgeSmall" + (x.move === best ? " best" : "");
    b.textContent = (x.move === best) ? `BEST ${x.score.toFixed(2)}` : x.score.toFixed(2);

    right.appendChild(b);
    row.appendChild(left);
    row.appendChild(right);
    scoresBoxEl.appendChild(row);
  });
}

function renderBoard(moveScores = null) {
  boardEl.innerHTML = "";
  const bestMove = moveScores && moveScores.length ? moveScores[0].move : null;

  for (let i = 0; i < 9; i++) {
    const btn = document.createElement("button");
    btn.className = "cell";
    btn.textContent = board[i] ?? "";
    btn.disabled = gameOver || board[i] !== null || (turn !== human);

    if (moveScores && board[i] === null) {
      const ms = moveScores.find(x => x.move === i);
      if (ms) {
        const tag = document.createElement("div");
        tag.className = "scoreTag" + (i === bestMove ? " best" : "");
        tag.textContent = `${ms.score.toFixed(2)}`;
        btn.appendChild(tag);

        if (i === bestMove) btn.style.outline = "2px solid #cfd6ff";
      }
    }

    btn.addEventListener("click", () => onHumanMove(i));
    boardEl.appendChild(btn);
  }
}

function endGame(winner) {
  gameOver = true;
  if (winner === "draw") setGameStatus("Draw.");
  else setGameStatus(`${winner} wins.`);
  renderScoresPanel(null);
  renderBoard(null);
}

function startGame() {
  board = Array(9).fill(null);
  gameOver = false;

  human = document.querySelector('input[name="humanMark"]:checked').value;
  ai = (human === "X") ? "O" : "X";
  turn = "X";

  resetXOHistory(); // ✅ clear XO history at new game

  if (evalModeEl.value === "ml" && !mlTrained) {
    setGameStatus("ML not trained yet. Using Heuristic until you train ML.");
  } else {
    setGameStatus(`Game started. Human=${human} AI=${ai}.`);
  }

  renderScoresPanel(null);
  renderBoard(null);

  if (ai === "X") {
    setGameStatus("AI starts. Thinking...");
    setTimeout(aiMove, 250);
  }
}

function clearBoardOnly() {
  board = Array(9).fill(null);
  gameOver = false;
  turn = "X";

  resetXOHistory(); // ✅ clear XO history at clear board

  setGameStatus("Board cleared. Press New Game to apply options.");
  renderScoresPanel(null);
  renderBoard(null);
}

function onHumanMove(i) {
  if (gameOver) return;
  if (turn !== human) return;
  if (board[i] !== null) return;

  board[i] = human;
  addXOHistory(human, i); // ✅ add to XO history

  const w = checkWinner(board);
  if (w) return endGame(w);

  turn = ai;

  const depth = depthFromDifficulty(difficultyEl.value);
  const scores = scoreAllAIMoves(board, depth);

  renderScoresPanel(scores);
  renderBoard(scores);

  setGameStatus("AI evaluating moves...");
  setTimeout(() => aiMove(scores), 350);
}

function aiMove(preScores = null) {
  if (gameOver) return;
  if (turn !== ai) return;

  const depth = depthFromDifficulty(difficultyEl.value);
  const scores = (preScores && preScores.length) ? preScores : scoreAllAIMoves(board, depth);
  const bestMove = scores[0].move;

  board[bestMove] = ai;
  addXOHistory(ai, bestMove); // ✅ add to XO history

  const w = checkWinner(board);
  if (w) return endGame(w);

  turn = human;
  setGameStatus("Your turn.");
  renderScoresPanel(null);
  renderBoard(null);
}

// ===================== CSV + Dataset UI =====================
function parseCSVForRows(text) {
  const lines = text.trim().split(/\r?\n/);
  const rows = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',').map(s => s.trim());
    if (cols.length < 7) continue;

    rows.push({
      f1_X_count: Number(cols[0]),
      f2_O_count: Number(cols[1]),
      f3_X_almost_win: Number(cols[2]),
      f4_O_almost_win: Number(cols[3]),
      f5_X_center: Number(cols[4]),
      f6_X_corners: Number(cols[5]),
      label: Number(cols[6])
    });
  }
  return rows;
}

function renderTablePreview(data) {
  tableContainer.innerHTML = '';
  if (!data.length) return;

  const headers = ['f1_X_count','f2_O_count','f3_X_almost_win','f4_O_almost_win','f5_X_center','f6_X_corners','label'];
  const table = document.createElement('table');

  const trh = document.createElement('tr');
  headers.forEach(h => {
    const th = document.createElement('th');
    th.textContent = h;
    trh.appendChild(th);
  });
  table.appendChild(trh);

  data.slice(0,10).forEach(row => {
    const tr = document.createElement('tr');
    headers.forEach(h => {
      const td = document.createElement('td');
      td.textContent = row[h];
      tr.appendChild(td);
    });
    table.appendChild(tr);
  });

  tableContainer.appendChild(table);
}

function rowToSearchText(row) {
  return `f1=${row.f1_X_count} f2=${row.f2_O_count} f3=${row.f3_X_almost_win} f4=${row.f4_O_almost_win} f5=${row.f5_X_center} f6=${row.f6_X_corners} label=${row.label}`.toLowerCase();
}

function renderDatasetList(filterText = '') {
  datasetListContainer.innerHTML = '';

  if (!dataset.length) {
    datasetListContainer.innerHTML = `<div class="hint">Load the CSV file to view all rows.</div>`;
    datasetCount.textContent = 'No dataset loaded.';
    return;
  }

  const q = filterText.trim().toLowerCase();
  const rows = q ? dataset.filter(r => rowToSearchText(r).includes(q)) : dataset;

  datasetCount.textContent = `Rows: ${dataset.length} | Showing: ${rows.length}`;

  rows.forEach((r, idx) => {
    const div = document.createElement('div');
    div.className = 'dataset-row';

    const meta = document.createElement('div');
    meta.className = 'dataset-meta';
    meta.textContent = `#${idx+1}  f1:${r.f1_X_count}  f2:${r.f2_O_count}  f3:${r.f3_X_almost_win}  f4:${r.f4_O_almost_win}  f5:${r.f5_X_center}  f6:${r.f6_X_corners}`;

    const pill = document.createElement('span');
    pill.className = `pill ${r.label === 1 ? 'one' : 'zero'}`;
    pill.textContent = `label=${r.label}`;

    div.appendChild(meta);
    div.appendChild(pill);
    datasetListContainer.appendChild(div);
  });
}

// ===================== ML Training from CSV =====================
function parseCSVForTraining(text) {
  const lines = text.trim().split(/\r?\n/);
  const rows = [];

  for (let i = 1; i < lines.length; i++) {
    const cols = lines[i].split(',').map(s => s.trim());
    if (cols.length < 7) continue;

    const f1 = Number(cols[0]);
    const f2 = Number(cols[1]);
    const f3 = Number(cols[2]);
    const f4 = Number(cols[3]);
    const f5 = Number(cols[4]);
    const f6 = Number(cols[5]);
    const labelRaw = Number(cols[6]);

    const y = (labelRaw === 1) ? 1 : 0;

    const x = [
      f1 / 9,
      f2 / 9,
      f3 / 2,
      f4 / 2,
      f5,
      f6 / 4
    ];

    rows.push({ x, y });
  }
  return rows;
}

function shuffle(arr) {
  for (let i = arr.length - 1; i > 0; i--) {
    const j = Math.floor(Math.random() * (i+1));
    [arr[i], arr[j]] = [arr[j], arr[i]];
  }
}

function trainLogReg(rows) {
  W = new Array(7).fill(0);
  for (let ep = 0; ep < EPOCHS; ep++) {
    shuffle(rows);
    for (const r of rows) {
      const x = r.x;
      const y = r.y;

      let z = W[0];
      for (let i = 0; i < 6; i++) z += W[i+1] * x[i];

      const p = sigmoid(z);
      const g = (p - y);

      W[0] -= LR * g;
      for (let i = 0; i < 6; i++) W[i+1] -= LR * g * x[i];
    }
  }
}

function mlPredictProbFromFeaturesRaw(f) {
  const x = [
    f.f1_X_count / 9,
    f.f2_O_count / 9,
    f.f3_X_almost_win / 2,
    f.f4_O_almost_win / 2,
    f.f5_X_center,
    f.f6_X_corners / 4
  ];

  let z = W[0];
  for (let i = 0; i < 6; i++) z += W[i+1] * x[i];
  return sigmoid(z);
}

// ===================== Manual Prediction UI =====================
const MAX_SCORE_ABS = 6;

function clearHighlights() {
  ['f1','f2','f3','f4','f5','f6'].forEach(id => {
    const field = document.getElementById(`field-${id}`);
    field.classList.remove('highlight');
  });
}

function highlightFeature(featureId) {
  const field = document.getElementById(`field-${featureId}`);
  if (field) field.classList.add('highlight');
}

function computeConfidence(score) {
  const pct = Math.round((Math.min(MAX_SCORE_ABS, Math.abs(score)) / MAX_SCORE_ABS) * 100);
  return clamp(pct, 0, 100);
}

function confidenceLevel(confidence) {
  if (confidence >= 75) return 'high';
  if (confidence >= 45) return 'medium';
  return 'low';
}

function ruleBasedPredictWithDetails(features) {
  let score = 0;
  const factors = [];

  if (features.f3_X_almost_win >= 1) { score += 3; factors.push({ text: '+3: X is close to winning (f3 >= 1)', feature: 'f3' }); }
  if (features.f4_O_almost_win >= 1) { score -= 2; factors.push({ text: '-2: O is close to winning (f4 >= 1)', feature: 'f4' }); }
  if (features.f5_X_center === 1) { score += 1; factors.push({ text: '+1: X controls the center (f5 = 1)', feature: 'f5' }); }
  if (features.f6_X_corners >= 1) { score += 1; factors.push({ text: '+1: X controls corners (f6 >= 1)', feature: 'f6' }); }
  if (features.f1_X_count > features.f2_O_count) {
    score += 1;
    factors.push({ text: '+1: X count is greater than O count (f1 > f2)', feature: 'f1' });
    factors.push({ text: '(Related) O count considered in this rule (f2)', feature: 'f2' });
  }

  const label = (score >= 2) ? 1 : 0;
  return { label, score, factors };
}

function renderHistory() {
  historyContainer.innerHTML = '';
  historyCount.textContent = `${manualHistory.length} items`;

  if (!manualHistory.length) {
    historyContainer.innerHTML = `<div class="hint">No manual predictions yet.</div>`;
    return;
  }

  manualHistory.slice().reverse().forEach(item => {
    const card = document.createElement('div');
    card.className = 'history-card';

    const top = document.createElement('div');
    top.className = 'history-top';

    const time = document.createElement('div');
    time.className = 'history-time';
    time.textContent = item.time;

    const tags = document.createElement('div');
    const t1 = document.createElement('span');
    t1.className = `tag ${item.label === 1 ? 'win' : 'lose'}`;
    t1.textContent = item.label === 1 ? 'label=1' : 'label=0';

    const t2 = document.createElement('span');
    t2.className = 'tag';
    t2.textContent = `conf=${item.confidence}%`;

    tags.appendChild(t1);
    tags.appendChild(t2);

    top.appendChild(time);
    top.appendChild(tags);

    const body = document.createElement('div');
    body.className = 'history-body';
    body.textContent =
      `f1:${item.features.f1_X_count}  f2:${item.features.f2_O_count}  f3:${item.features.f3_X_almost_win}  f4:${item.features.f4_O_almost_win}  f5:${item.features.f5_X_center}  f6:${item.features.f6_X_corners}`;

    card.appendChild(top);
    card.appendChild(body);
    historyContainer.appendChild(card);
  });
}

function addToHistory(features, label, confidence) {
  manualHistory.push({
    time: new Date().toLocaleString(),
    features: { ...features },
    label,
    confidence
  });
  renderHistory();
}

function resetManualUI(resetValues = true) {
  manualResult.className = '';
  manualResult.textContent = '';

  confidenceFill.style.width = '0%';
  confidenceBadge.className = 'badge';
  confidenceBadge.textContent = 'Confidence: -';

  breakdownList.innerHTML = '';
  clearHighlights();

  if (resetValues) {
    document.getElementById('f1').value = 1;
    document.getElementById('f2').value = 0;
    document.getElementById('f3').value = 0;
    document.getElementById('f4').value = 0;
    document.getElementById('f5').value = 0;
    document.getElementById('f6').value = 0;
  }
}

// ===================== Evaluate on Dataset =====================
function manualModelPredictLabel(row) {
  if (mlTrained) {
    const p = mlPredictProbFromFeaturesRaw(row);
    return p >= 0.5 ? 1 : 0;
  }
  return ruleBasedPredictWithDetails(row).label;
}

// ===================== Events =====================

// Load CSV
loadBtn.addEventListener('click', async () => {
  const file = csvFileInput.files && csvFileInput.files[0];
  if (!file) { loadStatus.textContent = 'Please choose a CSV file first.'; return; }

  const text = await file.text();
  dataset = parseCSVForRows(text);

  if (!dataset.length) { loadStatus.textContent = 'No rows parsed. Check CSV format.'; return; }

  loadStatus.textContent = `Loaded ${dataset.length} rows successfully.`;
  renderTablePreview(dataset);
  renderDatasetList('');
  datasetSearch.value = '';
});

// Search dataset
datasetSearch.addEventListener('input', (e) => renderDatasetList(e.target.value));

// Train ML
trainBtn.addEventListener('click', async () => {
  const file = csvFileInput.files && csvFileInput.files[0];
  if (!file) { trainStatus.textContent = 'Load the CSV first then train.'; mlTrained = false; return; }

  trainStatus.textContent = 'Reading CSV...';
  const text = await file.text();
  const rows = parseCSVForTraining(text);

  if (!rows.length) { trainStatus.textContent = 'No rows parsed for training.'; mlTrained = false; return; }

  trainStatus.textContent = `Training on ${rows.length} rows...`;
  trainLogReg(rows);

  let correct = 0;
  for (const r of rows) {
    let z = W[0];
    for (let i = 0; i < 6; i++) z += W[i+1] * r.x[i];
    const p = sigmoid(z);
    const pred = (p >= 0.5) ? 1 : 0;
    if (pred === r.y) correct++;
  }
  mlTrained = true;
  trainStatus.textContent = `ML trained ✔ Training accuracy: ${((correct / rows.length) * 100).toFixed(2)}%`;
});

// Evaluate dataset
evaluateBtn.addEventListener('click', () => {
  if (!dataset.length) {
    accuracyResult.className = 'error';
    accuracyResult.textContent = 'Please load the dataset first.';
    comparisonResult.textContent = '';
    return;
  }

  let correctModel = 0, correctAlways1 = 0, correctAlways0 = 0;
  dataset.forEach(row => {
    const pred = manualModelPredictLabel(row);
    if (pred === row.label) correctModel++;
    if (row.label === 1) correctAlways1++;
    if (row.label === 0) correctAlways0++;
  });

  const total = dataset.length;
  const modelAcc = ((correctModel / total) * 100).toFixed(2);
  const always1Acc = ((correctAlways1 / total) * 100).toFixed(2);
  const always0Acc = ((correctAlways0 / total) * 100).toFixed(2);

  accuracyResult.className = Number(modelAcc) >= 50 ? 'success' : 'error';
  accuracyResult.textContent = `Accuracy: ${modelAcc}% (${correctModel} / ${total})`;

  comparisonResult.className = 'neutral';
  comparisonResult.textContent =
    `Baseline — Always 1: ${always1Acc}% (${correctAlways1}/${total}) | Always 0: ${always0Acc}% (${correctAlways0}/${total})`;
});

// Game buttons
newGameBtn.addEventListener('click', startGame);
clearBoardBtn.addEventListener('click', clearBoardOnly);

// ✅ Clear XO History button
clearXOHistoryBtn.addEventListener('click', resetXOHistory);

// Manual predict
predictBtn.addEventListener('click', () => {
  const features = {
    f1_X_count: Number(document.getElementById('f1').value),
    f2_O_count: Number(document.getElementById('f2').value),
    f3_X_almost_win: Number(document.getElementById('f3').value),
    f4_O_almost_win: Number(document.getElementById('f4').value),
    f5_X_center: Number(document.getElementById('f5').value),
    f6_X_corners: Number(document.getElementById('f6').value)
  };

  const { label, score, factors } = ruleBasedPredictWithDetails(features);

  manualResult.className = label === 1 ? 'success' : 'error';
  manualResult.textContent = label === 1 ? 'X will likely win (label = 1)' : 'X will NOT likely win (label = 0)';

  const confidence = computeConfidence(score);
  confidenceFill.style.width = confidence + '%';

  const lvl = confidenceLevel(confidence);
  confidenceBadge.className = `badge ${lvl}`;
  confidenceBadge.textContent = `Confidence: ${confidence}% (${lvl.toUpperCase()})`;

  breakdownList.innerHTML = '';
  if (!factors.length) {
    const li = document.createElement('li');
    li.textContent = 'No strong factors triggered (score is low).';
    breakdownList.appendChild(li);
  } else {
    factors.forEach(item => {
      const li = document.createElement('li');
      li.textContent = item.text;
      breakdownList.appendChild(li);
    });
  }

  clearHighlights();
  const uniqueFeatures = new Set(factors.map(x => x.feature));
  uniqueFeatures.forEach(fid => highlightFeature(fid));

  addToHistory(features, label, confidence);
});

// Manual reset
resetManualBtn.addEventListener('click', () => resetManualUI(true));

// Clear manual history
clearHistoryBtn.addEventListener('click', () => {
  manualHistory = [];
  renderHistory();
});

// Init
renderHistory();
renderDatasetList('');
renderXOHistory();
renderBoard(null);
