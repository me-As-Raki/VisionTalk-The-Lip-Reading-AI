// script.js - simplified, compatible with your index.html
(() => {
  'use strict';

  // --- DOM SELECTORS (match your index.html) ---
  const $ = id => document.getElementById(id);
  const dropZone = $('drop-zone');
  const fileInput = $('file-input');
  const fileInfo = $('file-info');
  const fileNameEl = $('file-name');
  const fileSizeEl = $('file-size');
  const fileDurationEl = $('file-duration');
  const videoPreviewCard = $('video-preview-card');
  const videoPreview = $('video-preview');
  const uploadBtn = $('uploadBtn');
  const stopBtn = $('stopBtn');
  const statusEl = $('status');
  const progressBar = $('progressBar');
  const progressEl = $('progress');
  const transcriptOutput = $('transcript-output');
  const consoleOutput = $('console-output');
  const downloadBtn = $('download-txt-btn');
  const copyLogsBtn = $('copy-logs-btn');
  const copyTranscriptBtn = $('copy-transcript-btn');
  const clearFileBtn = $('clear-file-btn');
  const vantaSelect = $('vanta-effect');
  const themeToggle = $('theme-toggle');
  const glassToggle = $('glass-toggle');
  const toastContainer = $('toast-container');

  // --- state ---
  let selectedFile = null;
  let currentXhr = null;
  let vantaEffect = null;

  // --- utilities ---
  const prettyBytes = n => {
    if (!n && n !== 0) return '--';
    if (n < 1024) return n + ' B';
    if (n < 1024 * 1024) return (n / 1024).toFixed(1) + ' KB';
    return (n / (1024 * 1024)).toFixed(2) + ' MB';
  };

  const logConsole = (...args) => {
    const line = document.createElement('div');
    line.textContent = `[${new Date().toLocaleTimeString()}] ${args.map(a => typeof a === 'object' ? JSON.stringify(a) : String(a)).join(' ')}`;
    consoleOutput.appendChild(line);
    consoleOutput.scrollTop = consoleOutput.scrollHeight;
  };

  const showToast = (msg, kind = 'info', ms = 3500) => {
    const t = document.createElement('div');
    t.className = `toast ${kind}`;
    t.textContent = msg;
    toastContainer.appendChild(t);
    // show + auto remove
    requestAnimationFrame(() => t.classList.add('show'));
    setTimeout(() => {
      t.classList.remove('show');
      setTimeout(() => t.remove(), 300);
    }, ms);
  };

  // --- Vanta init (keeps your background selection) ---
  const initVanta = (type = 'NET') => {
    try { if (vantaEffect) vantaEffect.destroy(); } catch (e) {}
    vantaEffect = null;
    const map = { NET: window.VANTA?.NET, WAVES: window.VANTA?.WAVES, CELLS: window.VANTA?.CELLS, DOTS: window.VANTA?.DOTS };
    if (!type || type === 'NONE' || !map[type]) return;
    try {
      vantaEffect = map[type]({
        el: "#vanta-canvas",
        mouseControls: true, touchControls: true, gyroControls: false,
        scale: 1.0, scaleMobile: 1.0
      });
    } catch (e) { console.warn('Vanta init failed', e); }
  };

  // --- reset / clear UI ---
  const resetUI = () => {
    selectedFile = null;
    fileInput.value = '';
    fileInfo.style.display = 'none';
    videoPreviewCard.style.display = 'none';
    // revoke object URL if we set one
    try { if (videoPreview.src && videoPreview.src.startsWith('blob:')) URL.revokeObjectURL(videoPreview.src); } catch (e) {}
    videoPreview.removeAttribute('src');
    videoPreview.load?.();
    uploadBtn.disabled = true;
    stopBtn.disabled = true;
    transcriptOutput.value = '';
    downloadBtn.disabled = true;
    copyTranscriptBtn.disabled = true;
    statusEl.textContent = '';
    progressBar.style.display = 'none';
    progressEl.style.width = '0%';
    logConsole('UI reset');
  };

  // --- robust video detection (some MPG files have empty file.type) ---
  const isVideoFile = (file) => {
    if (!file) return false;
    if (file.type && file.type.startsWith('video/')) return true;
    // fallback to extension check
    return /\.(mp4|m4v|mov|webm|ogg|ogv|mpg|mpeg|m2v)$/i.test(file.name || '');
  };

  // --- handle selected file (fast path) ---
  const handleFileSelected = (file) => {
    resetUI();
    if (!isVideoFile(file)) {
      showToast('Please select a valid video file (mp4, webm, mpg, mov, ...).', 'warn');
      logConsole('Rejected non-video file:', file.name);
      return;
    }

    selectedFile = file;
    fileInfo.style.display = 'block';
    fileNameEl.textContent = file.name;
    fileSizeEl.textContent = prettyBytes(file.size);
    fileDurationEl.textContent = '...';
    transcriptOutput.value = '';
    downloadBtn.disabled = true;
    copyTranscriptBtn.disabled = true;

    // Use object URL (fast) — fixes large delay vs. dataURL
    try {
      const url = URL.createObjectURL(file);
      videoPreview.src = url;
      videoPreviewCard.style.display = 'block';
      videoPreview.preload = 'metadata';
      // remove listeners we might add repeatedly
      const onMeta = () => {
        fileDurationEl.textContent = (videoPreview.duration && !isNaN(videoPreview.duration)) ? `${videoPreview.duration.toFixed(2)} s` : '--';
        videoPreview.removeEventListener('loadedmetadata', onMeta);
      };
      videoPreview.addEventListener('loadedmetadata', onMeta);

      // Attempt to start playback ASAP when playable — but handle autoplay-block gracefully
      const onCanPlay = () => {
        // If browser blocks autoplay, this .play() will return a promise rejection — catch and ignore
        videoPreview.removeEventListener('canplay', onCanPlay);
        // small timeout to let browser decode first frames (helps mpg on some systems)
        setTimeout(async () => {
          try {
            // try to play — if blocked, user can still hit play
            const p = videoPreview.play();
            if (p && typeof p.then === 'function') {
              await p;
            }
            statusEl.textContent = 'Loaded — playing preview';
          } catch (err) {
            // autoplay blocked or other play error
            statusEl.textContent = 'Loaded — click play to preview';
            logConsole('Autoplay blocked or play failed:', err);
          }
        }, 80); // 80ms small delay helps very short mpgs
      };
      videoPreview.addEventListener('canplay', onCanPlay);

    } catch (err) {
      // fallback: FileReader -> dataURL (slower)
      logConsole('createObjectURL failed, falling back to dataURL', err);
      const fr = new FileReader();
      fr.onload = (e) => {
        videoPreview.src = e.target.result;
        videoPreviewCard.style.display = 'block';
      };
      fr.readAsDataURL(file);
    }

    uploadBtn.disabled = false;
    stopBtn.disabled = true;
    statusEl.textContent = 'Ready to upload';
    logConsole('File selected:', file.name, prettyBytes(file.size));
    showToast('File selected. Click "Upload & Predict".', 'info');
  };

  // --- upload & inference (XHR) ---
  const uploadAndPredict = () => {
    if (!selectedFile) {
      showToast('No file selected.', 'warn');
      return;
    }

    uploadBtn.disabled = true;
    stopBtn.disabled = false;
    progressBar.style.display = 'block';
    progressEl.style.width = '0%';
    statusEl.textContent = 'Uploading...';
    transcriptOutput.value = '';
    logConsole('Uploading file to /upload', selectedFile.name);
    showToast('Uploading video...', 'info');

    const form = new FormData();
    // your backend expects 'video' as field name earlier, keep that
    form.append('video', selectedFile, selectedFile.name);

    currentXhr = new XMLHttpRequest();
    currentXhr.open('POST', '/upload', true);

    currentXhr.upload.onprogress = (e) => {
      if (e.lengthComputable) {
        const pct = Math.round((e.loaded / e.total) * 100);
        progressEl.style.width = pct + '%';
        statusEl.textContent = `Uploading: ${pct}%`;
      }
    };

    currentXhr.onload = () => {
      try {
        if (currentXhr.status >= 200 && currentXhr.status < 300) {
          const j = JSON.parse(currentXhr.responseText || '{}');
          const text = j.prediction || j.transcript || j.text;
          if (text) {
            transcriptOutput.value = text;
            downloadBtn.disabled = false;
            copyTranscriptBtn.disabled = false;
            statusEl.textContent = 'Prediction received';
            logConsole('Prediction:', text);
            showToast('Prediction complete — check Results tab.', 'success');
            const resultsLink = document.querySelector('[data-target="results-panel"]');
            if (resultsLink) {
              resultsLink.classList.add('highlight');
              setTimeout(() => resultsLink.classList.remove('highlight'), 4200);
            }
          } else if (j.error) {
            statusEl.textContent = 'Server error';
            transcriptOutput.value = 'Error: ' + j.error + (j.trace ? ("\n\n" + j.trace) : '');
            logConsole('Server error:', j);
            showToast('Server returned an error. See console.', 'warn');
          } else {
            statusEl.textContent = 'Unexpected response';
            transcriptOutput.value = currentXhr.responseText;
            logConsole('Unexpected response:', currentXhr.responseText);
            showToast('Unexpected server response', 'warn');
          }
        } else {
          statusEl.textContent = `Upload failed (${currentXhr.status})`;
          transcriptOutput.value = currentXhr.responseText;
          logConsole('Upload failed:', currentXhr.status, currentXhr.responseText);
          showToast(`Upload failed (${currentXhr.status})`, 'warn');
        }
      } catch (err) {
        statusEl.textContent = 'Response parse error';
        transcriptOutput.value = currentXhr.responseText;
        logConsole('Parse error:', err, currentXhr.responseText);
        showToast('Could not parse server response.', 'warn');
      } finally {
        stopBtn.disabled = true;
        uploadBtn.disabled = false;
        progressBar.style.display = 'none';
        progressEl.style.width = '0%';
        currentXhr = null;
      }
    };

    currentXhr.onerror = () => {
      statusEl.textContent = 'Network error';
      logConsole('XHR network error');
      showToast('Network error during upload', 'warn');
      stopBtn.disabled = true;
      uploadBtn.disabled = false;
      progressBar.style.display = 'none';
      currentXhr = null;
    };

    currentXhr.onabort = () => {
      statusEl.textContent = 'Upload aborted';
      logConsole('Upload aborted by user');
      showToast('Upload aborted', 'info');
      stopBtn.disabled = true;
      uploadBtn.disabled = false;
      progressBar.style.display = 'none';
      currentXhr = null;
    };

    currentXhr.send(form);
  };

  // --- event wiring ---
  dropZone.addEventListener('click', () => fileInput.click());

  dropZone.addEventListener('dragover', (e) => {
    e.preventDefault();
    dropZone.classList.add('dragover');
  });
  dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
  dropZone.addEventListener('drop', (e) => {
    e.preventDefault();
    dropZone.classList.remove('dragover');
    const f = e.dataTransfer.files && e.dataTransfer.files[0];
    if (f) handleFileSelected(f);
  });

  fileInput.addEventListener('change', (e) => {
    const f = e.target.files && e.target.files[0];
    if (f) handleFileSelected(f);
  });

  // upload/stop
  uploadBtn.addEventListener('click', uploadAndPredict);
  stopBtn.addEventListener('click', () => currentXhr && currentXhr.abort());

  // clear file
  if (clearFileBtn) clearFileBtn.addEventListener('click', resetUI);

  // copy transcript
  if (copyTranscriptBtn) {
    copyTranscriptBtn.addEventListener('click', async () => {
      try {
        await navigator.clipboard.writeText(transcriptOutput.value || '');
        showToast('Transcript copied!', 'success');
      } catch (e) {
        showToast('Could not copy transcript.', 'warn');
      }
    });
  }

  // download
  if (downloadBtn) {
    downloadBtn.addEventListener('click', () => {
      if (!transcriptOutput.value) return;
      const blob = new Blob([transcriptOutput.value], { type: 'text/plain' });
      const url = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = url;
      a.download = (fileNameEl.textContent || 'transcript').replace(/\.[^/.]+$/, '') + '.txt';
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
      showToast('Download started', 'success');
    });
  }

  // copy logs
  if (copyLogsBtn) copyLogsBtn.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(consoleOutput.innerText || '');
      showToast('Logs copied!', 'success');
    } catch (e) {
      showToast('Could not copy logs.', 'warn');
    }
  });

  // navigation links
  document.querySelectorAll('.nav-link').forEach(link => {
    link.addEventListener('click', ev => {
      ev.preventDefault();
      document.querySelectorAll('.nav-link').forEach(n => n.classList.remove('active', 'highlight'));
      document.querySelectorAll('main .panel').forEach(p => p.classList.remove('active'));
      link.classList.add('active');
      const target = link.dataset.target;
      if (target) {
        const panel = document.getElementById(target);
        if (panel) panel.classList.add('active');
      }
    });
  });

  // settings
  if (vantaSelect) vantaSelect.addEventListener('change', () => initVanta(vantaSelect.value));
  if (themeToggle) themeToggle.addEventListener('change', () => document.body.classList.toggle('light-mode', themeToggle.checked));
  if (glassToggle) glassToggle.addEventListener('change', () => document.body.classList.toggle('glass-effect', glassToggle.checked));

  // init
  logConsole('UI ready');
  initVanta(vantaSelect?.value || 'NET');

})();
