const $ = (id) => document.getElementById(id);

const state = {
  books: [],
  activeBookName: null,
  activeBook: null,
  draftLevels: [],
  draftTitles: [],
  dirty: false,
  scanMode: localStorage.getItem('book_ocr_scan_mode') === '1',
  cpuThreads: 18,
  perfPreset: localStorage.getItem('book_ocr_perf_preset') || 'balanced',
  pollTimer: null,
  pcPollTimer: null,
  pcWasRunning: false,
  toastTimer: null,
};

const IMG_EXT_RE = /\.(jpe?g|png|webp)$/i;

function applyScanMode(isScan) {
  state.scanMode = Boolean(isScan);
  localStorage.setItem('book_ocr_scan_mode', state.scanMode ? '1' : '0');
  document.querySelectorAll('[data-scan-mode]').forEach((btn) => {
    const active = (btn.getAttribute('data-scan-mode') === 'true') === state.scanMode;
    btn.classList.toggle('active', active);
  });

  if (state.scanMode) {
    $('sidebarDropTitle').textContent = '스캔 PDF 또는 사진 여러 장';
    $('sidebarDropSub').textContent = '그림자 제거 · 기울기 보정 · EXIF 정렬 ON';
    $('heroDropBadge').textContent = 'SCAN';
    $('heroDropTitle').textContent = 'Google Drive 스캔 PDF 또는 책 사진을 끌어다 놓으세요';
    $('heroDropSub').textContent = 'JPG · PNG · WEBP 여러 장을 한 번에 올리면 1권의 PDF · EPUB · MD로 묶어줍니다';
  } else {
    $('sidebarDropTitle').textContent = 'PDF 끌어놓기 또는 선택';
    $('sidebarDropSub').textContent = '크롬 캡처 *_image.pdf · 여러 권 가능';
    $('heroDropBadge').textContent = 'PDF';
    $('heroDropTitle').textContent = '여기에 *_image.pdf 파일을 끌어다 놓으세요';
    $('heroDropSub').innerHTML = '또는 클릭해서 파일 선택 · 크롬 확장에서 <em>[Book OCR Studio로 바로 변환]</em> 클릭';
  }
}

document.querySelectorAll('[data-scan-mode]').forEach((btn) => {
  btn.addEventListener('click', () => {
    applyScanMode(btn.getAttribute('data-scan-mode') === 'true');
  });
});
applyScanMode(state.scanMode);

function fmtBytes(bytes) {
  if (!bytes || bytes <= 0) return '—';
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

function showToast(msg, duration = 2600) {
  const el = $('toast');
  el.textContent = msg;
  el.classList.remove('hidden');
  clearTimeout(state.toastTimer);
  state.toastTimer = setTimeout(() => el.classList.add('hidden'), duration);
}

async function api(path, options = {}) {
  const res = await fetch(path, options);
  if (!res.ok) {
    let errText = `요청 실패 (${res.status})`;
    try {
      const j = await res.json();
      if (j && j.detail) errText = j.detail;
    } catch (_) {}
    throw new Error(errText);
  }
  return res.json();
}

// Theme
function applyTheme(theme) {
  document.documentElement.setAttribute('data-theme', theme);
  localStorage.setItem('book_ocr_theme', theme);
  $('themeIcon').textContent = theme === 'dark' ? '☀' : '◐';
}
applyTheme(localStorage.getItem('book_ocr_theme') || 'light');
$('themeToggle').addEventListener('click', () => {
  const cur = document.documentElement.getAttribute('data-theme') || 'light';
  applyTheme(cur === 'dark' ? 'light' : 'dark');
});

function getPerfConfig(preset = state.perfPreset) {
  const t = Math.max(4, Number(state.cpuThreads) || 18);
  if (preset === 'quiet') {
    return { workers: Math.max(2, Math.min(4, Math.floor(t * 0.25))), chunk_pages: 15 };
  }
  if (preset === 'turbo') {
    return { workers: Math.max(4, Math.min(12, Math.floor(t * 0.67))), chunk_pages: 25 };
  }
  return { workers: Math.max(2, Math.min(8, Math.floor(t * 0.45))), chunk_pages: 20 };
}

function refreshPresetSpecs() {
  ['quiet', 'balanced', 'turbo'].forEach((key) => {
    const el = document.querySelector(`[data-spec="${key}"]`);
    if (!el) return;
    const cfg = getPerfConfig(key);
    el.textContent = `${cfg.workers}W · ${cfg.chunk_pages}쪽`;
  });
}

function applyPerfPreset(preset) {
  const valid = ['quiet', 'balanced', 'turbo'].includes(preset) ? preset : 'balanced';
  state.perfPreset = valid;
  localStorage.setItem('book_ocr_perf_preset', valid);
  document.querySelectorAll('#perfPresets .preset-card').forEach((btn) => {
    const active = btn.getAttribute('data-preset') === valid;
    btn.classList.toggle('active', active);
    btn.setAttribute('aria-checked', active ? 'true' : 'false');
  });
  refreshPresetSpecs();
}

document.querySelectorAll('#perfPresets .preset-card').forEach((btn) => {
  btn.addEventListener('click', () => {
    applyPerfPreset(btn.getAttribute('data-preset'));
  });
});
applyPerfPreset(state.perfPreset);

// Hardware info
async function loadHealth() {
  try {
    const h = await api('/api/health');
    const devs = (h.openvino_devices || []).join('/');
    state.cpuThreads = Number(h.cpu_threads) || 18;
    $('hwPill').textContent = `${h.cpu_threads}T · ${devs || 'CPU'} · ${h.git_commit}`;
    refreshPresetSpecs();
  } catch (_) {
    $('hwPill').textContent = '서버 오프라인';
  }
}

// Library list
async function loadBooks() {
  try {
    const data = await api('/api/books');
    state.books = data.books || [];
    $('bookCountBadge').textContent = String(state.books.length);
    renderBookList();
  } catch (_) {}
}

function statusLabel(status) {
  if (status === 'running') return '변환 중';
  if (status === 'done') return '완료';
  if (status === 'error') return '오류';
  if (status === 'partial') return '중단됨';
  return '대기';
}

function renderBookList() {
  const list = $('bookList');
  list.innerHTML = '';

  if (state.books.length === 0) {
    const empty = document.createElement('div');
    empty.className = 'muted';
    empty.style.padding = '12px 6px';
    empty.textContent = '아직 변환된 책이 없습니다.';
    list.appendChild(empty);
    return;
  }

  for (const b of state.books) {
    const item = document.createElement('div');
    item.className = `book-item${b.name === state.activeBookName ? ' active' : ''}`;
    item.addEventListener('click', () => selectBook(b.name));

    let thumbEl;
    if (b.has_cover) {
      thumbEl = document.createElement('img');
      thumbEl.className = 'book-item-thumb';
      thumbEl.src = `/api/books/${encodeURIComponent(b.name)}/cover?t=${Math.floor(b.updated_at || 0)}`;
      thumbEl.alt = b.name;
    } else {
      thumbEl = document.createElement('div');
      thumbEl.className = 'book-item-thumb';
      thumbEl.textContent = 'PDF';
    }

    const info = document.createElement('div');
    info.className = 'book-item-info';

    const nameEl = document.createElement('div');
    nameEl.className = 'book-item-name';
    nameEl.textContent = b.name;

    const meta = document.createElement('div');
    meta.className = 'book-item-meta';
    const dot = document.createElement('span');
    dot.className = `dot-status ${b.status}`;
    const metaTxt = document.createElement('span');
    const pagesPart = b.page_count > 0 ? `${b.page_count}쪽 · ` : '';
    metaTxt.textContent = `${pagesPart}${statusLabel(b.status)}`;
    meta.appendChild(dot);
    meta.appendChild(metaTxt);

    info.appendChild(nameEl);
    info.appendChild(meta);

    const del = document.createElement('button');
    del.className = 'book-del-btn';
    del.title = '삭제';
    del.textContent = '✕';
    del.addEventListener('click', async (ev) => {
      ev.stopPropagation();
      if (!confirm(`"${b.name}" 폴더와 결과 파일을 삭제할까요?`)) return;
      try {
        await api(`/api/books/${encodeURIComponent(b.name)}`, { method: 'DELETE' });
        if (state.activeBookName === b.name) {
          state.activeBookName = null;
          state.activeBook = null;
          renderWorkspace();
        }
        await loadBooks();
        showToast('삭제되었습니다.');
      } catch (err) {
        showToast(err.message);
      }
    });

    item.appendChild(thumbEl);
    item.appendChild(info);
    item.appendChild(del);
    list.appendChild(item);
  }
}

async function selectBook(bookName, resetDraft = true) {
  state.activeBookName = bookName;
  const u = new URL(location.href);
  u.searchParams.set('book', bookName);
  history.replaceState(null, '', u.toString());
  renderBookList();

  try {
    const detail = await api(`/api/books/${encodeURIComponent(bookName)}`);
    state.activeBook = detail;
    if (resetDraft || !state.dirty) {
      state.draftLevels = [...(detail.current_levels || detail.stage1_levels || [])];
      state.draftTitles = (detail.heading_entries || []).map((e) => e.title || '');
      state.dirty = false;
    }
    renderWorkspace();
    schedulePolling();
  } catch (err) {
    showToast(err.message);
  }
}

function schedulePolling() {
  clearTimeout(state.pollTimer);
  const b = state.activeBook;
  if (b && b.status === 'running') {
    state.pollTimer = setTimeout(async () => {
      await loadBooks();
      if (state.activeBookName) {
        await selectBook(state.activeBookName, false);
      }
    }, 650);
  }
}

function updateStepper(book) {
  const steps = ['split', 'ocr', 'structure', 'export'];
  const stage = (book.job && book.job.stage) || (book.status === 'done' ? 'done' : 'idle');
  let activeIdx = -1;
  if (stage === 'split') activeIdx = 0;
  else if (stage === 'ocr') activeIdx = 1;
  else if (stage === 'structure') activeIdx = 2;
  else if (stage === 'export') activeIdx = 3;
  else if (stage === 'done' || book.status === 'done') activeIdx = 4;

  steps.forEach((key, idx) => {
    const el = document.querySelector(`.step[data-step="${key}"]`);
    if (!el) return;
    el.classList.remove('active', 'done');
    if (idx < activeIdx) el.classList.add('done');
    else if (idx === activeIdx) el.classList.add('active');
  });
}

function renderWorkspace() {
  const b = state.activeBook;
  if (!b) {
    $('emptyView').classList.remove('hidden');
    $('bookView').classList.add('hidden');
    return;
  }

  $('emptyView').classList.add('hidden');
  $('bookView').classList.remove('hidden');

  $('bookTitle').textContent = b.name;
  $('bookDirText').textContent = b.book_dir || '';
  $('bookPagesMeta').textContent = b.page_count > 0 ? `단면 ${b.page_count}페이지` : (b.chunk_done > 0 ? `청크 ${b.chunk_done}개 완료` : '준비 중');

  const badge = $('bookStatusBadge');
  badge.className = `status-badge ${b.status}`;
  badge.textContent = statusLabel(b.status);

  if (b.has_cover) {
    $('bookCover').src = `/api/books/${encodeURIComponent(b.name)}/cover?t=${Math.floor(b.updated_at || 0)}`;
    $('bookCover').classList.remove('hidden');
    $('bookCoverFallback').classList.add('hidden');
  } else {
    $('bookCover').classList.add('hidden');
    $('bookCoverFallback').classList.remove('hidden');
  }

  $('resumeBtn').classList.toggle('hidden', b.status === 'running' || b.status === 'done');

  updateStepper(b);

  // Progress card
  const showProgress = b.status === 'running' || b.status === 'error';
  $('progressCard').classList.toggle('hidden', !showProgress);
  if (showProgress && b.job) {
    $('progressTitle').textContent = b.status === 'error' ? '오류가 발생했습니다' : '변환 진행 중...';
    $('progressMessage').textContent = b.job.message || '';
    const pct = Math.max(0, Math.min(100, Number(b.job.percent) || 0));
    $('progressPct').textContent = `${pct.toFixed(0)}%`;
    $('progressFill').style.width = `${pct}%`;
    if (b.job.speed && b.job.speed > 0) {
      $('progressSpeed').textContent = `${b.job.speed.toFixed(2)} 쪽/초`;
      $('progressSpeed').classList.remove('hidden');
    } else {
      $('progressSpeed').classList.add('hidden');
    }
  }

  // Outputs
  const hasAnyOut = b.outputs && (b.outputs.pdf.exists || b.outputs.epub.exists || b.outputs.md.exists);
  $('outputsSection').classList.toggle('hidden', !hasAnyOut);
  if (hasAnyOut) {
    const enc = encodeURIComponent(b.name);
    $('dlPdf').classList.toggle('hidden', !b.outputs.pdf.exists);
    $('sizePdf').textContent = fmtBytes(b.outputs.pdf.size);
    $('dlPdf').href = `/api/books/${enc}/download/pdf`;
    $('dlEpub').classList.toggle('hidden', !b.outputs.epub.exists);
    $('sizeEpub').textContent = fmtBytes(b.outputs.epub.size);
    $('dlEpub').href = `/api/books/${enc}/download/epub`;
    $('dlMd').classList.toggle('hidden', !b.outputs.md.exists);
    $('sizeMd').textContent = fmtBytes(b.outputs.md.size);
    $('dlMd').href = `/api/books/${enc}/download/md`;
  }

  // TOC Studio
  const entries = b.heading_entries || [];
  const showToc = b.status !== 'running' && (entries.length > 0 || (b.has_toc_meta && b.page_count > 0 && b.status === 'done'));
  $('tocStudio').classList.toggle('hidden', !showToc);
  if (showToc) {
    const srcBadge = $('tocSourceBadge');
    const pt = b.printed_toc_pages || [];
    const ptLabel = pt.length === 1 ? `p.${pt[0]}` : (pt.length > 1 ? `p.${pt[0]}~${pt[pt.length - 1]}` : '');
    if (b.toc_source === 'gemini_search' || b.toc_source === 'gemini') {
      srcBadge.textContent = `✨ Gemini 완성${ptLabel ? ` · 인쇄 목차 ${ptLabel}` : ''}`;
      srcBadge.classList.remove('hidden');
    } else if (ptLabel) {
      srcBadge.textContent = `📑 인쇄 목차 자동 감지 (${ptLabel})`;
      srcBadge.classList.remove('hidden');
    } else {
      srcBadge.classList.add('hidden');
    }
    renderTocList(entries, state.draftLevels, state.draftTitles);
  }
}

function renderTocList(entries, levels, titles) {
  const list = $('tocList');
  list.innerHTML = '';

  const maxH = Math.max(0.01, ...entries.map((e) => Number(e.line_h_ratio) || 0));
  const kept = levels.filter((lv) => lv > 0).length;
  const dropped = levels.length - kept;
  $('tocStats').textContent = `제목 ${kept}개 사용 중` + (dropped > 0 ? ` · ${dropped}개 제거됨` : '');
  $('dirtyBadge').classList.toggle('hidden', !state.dirty);
  $('saveTocBtn').disabled = !state.dirty;

  entries.forEach((e, idx) => {
    const lv = Number(levels[idx] ?? 2);
    const row = document.createElement('div');
    row.className = `toc-row lv-${lv}${lv === 0 ? ' dropped' : ''}`;

    const titleWrap = document.createElement('div');
    titleWrap.className = 'toc-row-title';
    const titleInput = document.createElement('input');
    titleInput.type = 'text';
    titleInput.className = 'toc-title-input';
    titleInput.value = titles && titles[idx] !== undefined ? titles[idx] : (e.title || '');
    titleInput.addEventListener('input', () => {
      state.draftTitles[idx] = titleInput.value;
      state.dirty = true;
      $('dirtyBadge').classList.remove('hidden');
      $('saveTocBtn').disabled = false;
    });
    titleWrap.appendChild(titleInput);

    // Visual font-height indicator
    const hBar = document.createElement('div');
    hBar.className = 'toc-height-bar';
    const hRatio = Number(e.line_h_ratio) || 0;
    hBar.title = hRatio > 0 ? `글자 높이 ${(hRatio * 100).toFixed(1)}%` : '높이 정보 없음';
    const hFill = document.createElement('div');
    hFill.className = 'toc-height-fill';
    hFill.style.width = `${Math.max(10, Math.round((hRatio / maxH) * 100))}%`;
    hBar.appendChild(hFill);

    const pagePill = document.createElement('span');
    pagePill.className = 'toc-page-pill';
    pagePill.textContent = `p.${e.page_num}`;

    const btnGroup = document.createElement('div');
    btnGroup.className = 'lvl-group';
    [
      { val: 1, label: 'L1', cls: 'l1' },
      { val: 2, label: 'L2', cls: 'l2' },
      { val: 3, label: 'L3', cls: 'l3' },
      { val: 0, label: '✕', cls: 'l0' },
    ].forEach((opt) => {
      const btn = document.createElement('button');
      btn.className = `lvl-btn ${opt.cls}${lv === opt.val ? ' active' : ''}`;
      btn.textContent = opt.label;
      btn.title = opt.val === 0 ? '제목에서 제거 (본문으로 강등)' : `${opt.label} 수준으로 변경`;
      btn.addEventListener('click', () => {
        state.draftLevels[idx] = opt.val;
        state.dirty = true;
        renderTocList(entries, state.draftLevels, state.draftTitles);
      });
      btnGroup.appendChild(btn);
    });

    row.appendChild(titleWrap);
    row.appendChild(hBar);
    row.appendChild(pagePill);
    row.appendChild(btnGroup);
    list.appendChild(row);
  });
}

// Upload handling
async function uploadFiles(fileList) {
  const all = Array.from(fileList || []);
  const pdfFiles = all.filter((f) => f.name.toLowerCase().endsWith('.pdf'));
  const imgFiles = all.filter((f) => IMG_EXT_RE.test(f.name));

  if (pdfFiles.length === 0 && imgFiles.length === 0) {
    showToast('PDF 또는 이미지(.jpg, .png, .webp) 파일을 선택해 주세요.');
    return;
  }

  let lastName = null;

  // Bundle image files into ONE book upload with scan_mode=true
  if (imgFiles.length > 0) {
    if (!state.scanMode) {
      applyScanMode(true);
      showToast('사진이 감지되어 종이책 스캔 모드로 자동 전환했습니다.');
    }
    const sortedImgs = [...imgFiles].sort((a, b) => a.name.localeCompare(b.name, undefined, { numeric: true }));
    const rawStem = sortedImgs[0].name.replace(/\.[^.]+$/, '');
    const defaultTitle = rawStem.replace(/[_\-\s]*\d+$/, '').trim() || rawStem || '스캔한_책';
    let bookTitle = defaultTitle;
    let shouldUploadImgs = true;
    if (sortedImgs.length > 1) {
      const entered = prompt(`사진 ${sortedImgs.length}장을 1권으로 묶어 변환합니다.\n책 제목을 입력하세요:`, defaultTitle);
      if (entered === null) {
        if (pdfFiles.length === 0) return;
        shouldUploadImgs = false;
      } else {
        bookTitle = entered.trim() || defaultTitle;
      }
    }

    if (shouldUploadImgs) {
      const perf = getPerfConfig();
      const fd = new FormData();
      sortedImgs.forEach((img) => fd.append('files', img));
      fd.append('book_title', bookTitle);
      fd.append('scan_mode', 'true');
      fd.append('split_mode', $('optSplitMode').value || 'auto');
      fd.append('workers', String(perf.workers));
      fd.append('chunk_pages', String(perf.chunk_pages));
      try {
        const res = await api('/api/upload', { method: 'POST', body: fd });
        lastName = res.book_name;
        showToast(`"${res.book_name}" (${sortedImgs.length}장) 스캔 보정 변환 시작!`);
      } catch (err) {
        showToast(err.message);
      }
    }
  }

  // Upload each PDF as an individual book
  const perf = getPerfConfig();
  for (const file of pdfFiles) {
    const fd = new FormData();
    fd.append('file', file);
    fd.append('scan_mode', state.scanMode ? 'true' : 'false');
    fd.append('split_mode', $('optSplitMode').value || 'auto');
    fd.append('workers', String(perf.workers));
    fd.append('chunk_pages', String(perf.chunk_pages));
    try {
      const res = await api('/api/upload', { method: 'POST', body: fd });
      lastName = res.book_name;
      const modeLabel = state.scanMode ? '스캔 보정 ' : '';
      showToast(`"${res.book_name}" ${modeLabel}병렬 변환 시작!`);
    } catch (err) {
      showToast(err.message);
    }
  }

  await loadBooks();
  if (lastName) await selectBook(lastName, true);
}

function wireDropzone(el) {
  el.addEventListener('click', () => $('fileInput').click());
  el.addEventListener('dragover', (e) => {
    e.preventDefault();
    el.classList.add('dragover');
  });
  el.addEventListener('dragleave', () => el.classList.remove('dragover'));
  el.addEventListener('drop', (e) => {
    e.preventDefault();
    el.classList.remove('dragover');
    uploadFiles(e.dataTransfer.files);
  });
}
wireDropzone($('sidebarDrop'));
wireDropzone($('heroDrop'));
$('fileInput').addEventListener('change', (e) => {
  uploadFiles(e.target.files);
  e.target.value = '';
});

// Actions
$('openFolderBtn').addEventListener('click', async () => {
  if (!state.activeBookName) return;
  try {
    await api(`/api/books/${encodeURIComponent(state.activeBookName)}/open-folder`, { method: 'POST' });
  } catch (err) {
    showToast(err.message);
  }
});

$('resumeBtn').addEventListener('click', async () => {
  if (!state.activeBookName) return;
  const perf = getPerfConfig();
  try {
    await api(`/api/books/${encodeURIComponent(state.activeBookName)}/resume`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        split_mode: $('optSplitMode').value || 'auto',
        workers: perf.workers,
        chunk_pages: perf.chunk_pages,
        scan_mode: state.scanMode,
      }),
    });
    showToast('이어서 변환을 시작했습니다!');
    await selectBook(state.activeBookName, false);
  } catch (err) {
    showToast(err.message);
  }
});

$('copyPromptBtn').addEventListener('click', async () => {
  const prompt = state.activeBook && state.activeBook.toc_prompt;
  if (!prompt) {
    showToast('복사할 제목 목록이 없습니다.');
    return;
  }
  await navigator.clipboard.writeText(prompt);
  showToast('프롬프트 복사됨! Shift+Alt+G → Ctrl+V → Enter');
});

$('applyJsonBtn').addEventListener('click', async () => {
  const raw = ($('geminiJsonInput').value || '').trim();
  if (!raw || !state.activeBookName) {
    showToast('제미나이가 출력한 JSON 배열을 붙여넣어 주세요.');
    return;
  }
  $('applyJsonBtn').disabled = true;
  try {
    const updated = await api(`/api/books/${encodeURIComponent(state.activeBookName)}/toc`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ reviewed_json: raw }),
    });
    state.activeBook = updated;
    state.draftLevels = [...(updated.current_levels || [])];
    state.draftTitles = (updated.heading_entries || []).map((e) => e.title || '');
    state.dirty = false;
    $('geminiJsonInput').value = '';
    renderWorkspace();
    showToast('제미나이 JSON 반영 및 PDF · EPUB · MD 재조립 완료!');
  } catch (err) {
    showToast(err.message, 3600);
  } finally {
    $('applyJsonBtn').disabled = false;
  }
});

$('aiTocBtn').addEventListener('click', async () => {
  if (!state.activeBookName) return;
  const btn = $('aiTocBtn');
  const prev = btn.textContent;
  btn.disabled = true;
  btn.textContent = '재구성 중...';
  try {
    const updated = await api(`/api/books/${encodeURIComponent(state.activeBookName)}/ai-toc`, {
      method: 'POST',
    });
    state.activeBook = updated;
    state.draftLevels = [...(updated.current_levels || [])];
    state.draftTitles = (updated.heading_entries || []).map((e) => e.title || '');
    state.dirty = false;
    renderWorkspace();
    showToast('인쇄 목차 자동 재분석 및 PDF · EPUB · MD 재생성 완료!');
  } catch (err) {
    showToast(err.message, 4000);
  } finally {
    btn.disabled = false;
    btn.textContent = prev;
  }
});

$('saveTocBtn').addEventListener('click', async () => {
  if (!state.activeBookName || !state.dirty) return;
  $('saveTocBtn').disabled = true;
  try {
    const updated = await api(`/api/books/${encodeURIComponent(state.activeBookName)}/toc`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ levels: state.draftLevels, titles: state.draftTitles }),
    });
    state.activeBook = updated;
    state.draftLevels = [...(updated.current_levels || [])];
    state.draftTitles = (updated.heading_entries || []).map((e) => e.title || '');
    state.dirty = false;
    renderWorkspace();
    showToast('목차 변경사항 적용 및 재조립 완료!');
  } catch (err) {
    showToast(err.message, 3600);
    $('saveTocBtn').disabled = false;
  }
});

$('previewMdBtn').addEventListener('click', () => {
  $('mdPreviewContent').textContent = (state.activeBook && state.activeBook.md_preview) || '(내용 없음)';
  $('mdModal').classList.remove('hidden');
});
$('closeMdBtn').addEventListener('click', () => $('mdModal').classList.add('hidden'));
$('mdModalBackdrop').addEventListener('click', () => $('mdModal').classList.add('hidden'));
$('copyMdBtn').addEventListener('click', async () => {
  if (!state.activeBookName) return;
  try {
    const res = await fetch(`/api/books/${encodeURIComponent(state.activeBookName)}/download/md`);
    const txt = await res.text();
    await navigator.clipboard.writeText(txt);
    showToast('Markdown 전체 복사 완료! AI에 바로 붙여넣으세요.');
  } catch (err) {
    showToast('복사 실패: ' + err.message);
  }
});

$('gitPullBtn').addEventListener('click', async () => {
  $('gitPullBtn').disabled = true;
  try {
    const res = await api('/api/git-pull', { method: 'POST' });
    showToast(res.ok ? `동기화 완료 (${res.git_commit || ''})` : `동기화 실패: ${res.message}`, 3200);
    await loadHealth();
  } catch (err) {
    showToast(err.message);
  } finally {
    $('gitPullBtn').disabled = false;
  }
});

// PC Screen Auto-Capture Modal & Live Polling
function openPcCapModal() {
  $('pcCapModal').classList.remove('hidden');
  pollPcCaptureStatus();
}
function closePcCapModal() {
  $('pcCapModal').classList.add('hidden');
}

$('openPcCapBtn').addEventListener('click', openPcCapModal);
$('heroPcCapBtn').addEventListener('click', openPcCapModal);
$('closePcCapBtn').addEventListener('click', closePcCapModal);
$('pcCapBackdrop').addEventListener('click', closePcCapModal);

$('pcCountdown').addEventListener('input', () => {
  const sec = Math.max(2, parseInt($('pcCountdown').value, 10) || 5);
  $('startPcCapBtn').textContent = `● 캡처 시작 (${sec}초 후)`;
});

function renderPcCapStatus(st) {
  if (!st) return;
  const running = Boolean(st.running);
  const modalOpen = !$('pcCapModal').classList.contains('hidden');
  const box = $('pcCapStatusBox');
  const showBox = running || st.phase === 'error' || st.phase === 'done';

  box.classList.toggle('hidden', !showBox);
  box.classList.remove('error', 'done');
  if (st.phase === 'error') box.classList.add('error');
  if (st.phase === 'done') box.classList.add('done');

  if (st.phase === 'countdown') {
    $('pcCapStatusTitle').textContent = `${st.countdown}초 후 캡처 시작!`;
  } else if (st.phase === 'capturing') {
    $('pcCapStatusTitle').textContent = `캡처 진행 중 · ${st.page_count || 0}페이지`;
  } else if (st.phase === 'saving') {
    $('pcCapStatusTitle').textContent = 'PDF로 저장하는 중...';
  } else if (st.phase === 'done') {
    $('pcCapStatusTitle').textContent = `완료 (${st.page_count || 0}페이지)`;
  } else if (st.phase === 'error') {
    $('pcCapStatusTitle').textContent = '캡처 중단됨';
  } else {
    $('pcCapStatusTitle').textContent = '대기 중';
  }
  $('pcCapStatusMsg').textContent = st.message || '';

  $('startPcCapBtn').classList.toggle('hidden', running);
  $('stopPcCapBtn').classList.toggle('hidden', !running);
  $('pcCapBanner').classList.toggle('hidden', !running || modalOpen);
  if (running) {
    $('pcCapBannerText').textContent =
      st.phase === 'countdown'
        ? `PC 캡처 ${st.countdown}초 후 시작 — 대상 앱을 클릭하세요`
        : `PC 캡처 중 · ${st.page_count || 0}장 (F9/Esc 중지)`;
  }
}

async function pollPcCaptureStatus() {
  clearTimeout(state.pcPollTimer);
  try {
    const st = await api('/api/pc-capture/status');
    renderPcCapStatus(st);
    if (state.pcWasRunning && !st.running) {
      state.pcWasRunning = false;
      await loadBooks();
      if (st.phase === 'done' && st.book_name) {
        showToast(st.message || 'PC 화면 캡처 완료!', 3800);
        if (st.auto_ocr_started) {
          closePcCapModal();
        }
        await selectBook(st.book_name, true);
      } else if (st.phase === 'error') {
        showToast(st.message || '캡처 오류', 4500);
      }
      return;
    }
    if (st.running) {
      state.pcWasRunning = true;
      state.pcPollTimer = setTimeout(pollPcCaptureStatus, 450);
    }
  } catch (_) {}
}

$('startPcCapBtn').addEventListener('click', async () => {
  const perf = getPerfConfig();
  const payload = {
    book_title: $('pcBookTitle').value.trim(),
    target_mode: $('pcTargetMode').value,
    turn_mode: $('pcTurnMode').value,
    countdown_sec: Math.max(2, parseInt($('pcCountdown').value, 10) || 5),
    no_change_timeout_sec: Math.max(2, parseInt($('pcNoChange').value, 10) || 5),
    max_pages: Math.max(0, parseInt($('pcMaxPages').value, 10) || 0),
    auto_ocr: $('pcAutoOcr').checked,
    split_mode: $('optSplitMode').value || 'auto',
    workers: perf.workers,
    chunk_pages: perf.chunk_pages,
    scan_mode: state.scanMode,
  };
  try {
    const res = await api('/api/pc-capture/start', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    state.pcWasRunning = true;
    renderPcCapStatus(res.status);
    closePcCapModal();
    pollPcCaptureStatus();
    showToast(`${payload.countdown_sec}초 후 캡처 시작! 전자책 창을 앞으로 놓으세요.`, 3500);
  } catch (err) {
    showToast(err.message, 3600);
  }
});

async function stopPcCapture() {
  try {
    const res = await api('/api/pc-capture/stop', { method: 'POST' });
    renderPcCapStatus(res.status);
  } catch (err) {
    showToast(err.message);
  }
}
$('stopPcCapBtn').addEventListener('click', stopPcCapture);
$('pcCapBannerStop').addEventListener('click', stopPcCapture);

(async function init() {
  await Promise.all([loadHealth(), loadBooks()]);
  pollPcCaptureStatus();
  const params = new URLSearchParams(location.search);
  const requested = params.get('book');
  if (requested) {
    await selectBook(requested, true);
  } else if (state.books.length > 0 && state.books[0].status === 'running') {
    await selectBook(state.books[0].name, true);
  }
})();
