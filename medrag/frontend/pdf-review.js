(() => {
  const dialog = $("pdfReviewDialog");
  const list = $("pdfReviewList");
  const upload = $("pdfReviewUpload");
  const status = $("pdfReviewStatus");
  const workspace = $("pdfReviewWorkspace");
  const blockSelect = $("pdfReviewBlocks");
  const anchorSelect = $("pdfReviewAnchors");
  const type = $("pdfReviewType");
  const level = $("pdfReviewLevel");
  const text = $("pdfReviewText");
  const table = $("pdfReviewTable");
  const excluded = $("pdfReviewExcluded");
  const image = $("pdfReviewImage");
  const highlight = $("pdfReviewHighlight");
  const indexButton = $("pdfReviewIndexButton");
  const indexScope = $("pdfReviewIndexKb");
  const chunkStrategy = $("pdfReviewChunkStrategy");
  const confirmed = $("pdfReviewConfirmed");
  const publish = $("pdfReviewPublish");
  const summary = $("pdfReviewCleaningSummary");
  const indexStages = {
    queued: "等待入库", chunking: "父子分块中", semantic_analysis: "分析语义边界", configuration: "检查配置",
    milvus_setup: "检查 Milvus", embedding: "生成向量", writing: "写入索引",
    validating: "校验代次", activating: "激活索引", completed: "索引完成",
  };
  const labels = {queued: "待解析", parsing: "MinerU 解析中", cleaning: "规则初洗中", failed: "处理失败", review: "待人工二次核查", published: "已发布"};
  const parseSteps = {
    starting_mineru: "启动 MinerU", preparing_models: "准备解析模型", downloading_models: "下载解析模型",
    recognizing_layout: "识别版面", recognizing_tables: "识别表格", recognizing_text: "识别文字",
    recognizing_formulas: "识别公式", processing_pages: "整理页面", writing_output: "写出解析结果",
  };
  const flags = {check_layout: "检查版面与阅读顺序", check_text: "检查识别文字", check_margin: "检查页眉页脚", repeated_margin: "重复页眉页脚", cleaned_whitespace: "已整理空白或修正断行"};
  let document = null;
  let selected = 0;
  let dirty = false;
  let busy = false;
  let imageUrl = "";
  let previewRequest = null;
  let poll = null;
  let indexPoll = null;
  let indexReady = "";
  const noticedDirectIndexes = new Set();

  function setStatus(message) {
    status.textContent = message;
  }

  async function request(path = "", options) {
    const response = await authorizedFetch(`${getApiBase()}/pdf-reviews${path}`, options);
    if (!response.ok) {
      const error = await response.json().catch(() => ({}));
      throw new Error(error.message || `请求失败 (${response.status})`);
    }
    return response;
  }

  function jsonRequest(path, method, payload) {
    return request(path, {
      method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload),
    });
  }

  async function action(callback) {
    if (busy) return;
    busy = true;
    workspace.inert = true;
    try {
      await callback();
    } catch (error) {
      setStatus(error.message);
    } finally {
      workspace.inert = false;
      busy = false;
    }
  }

  async function loadList() {
    if (!dialog.open || !workspace.hidden) return;
    const {enabled, documents} = await (await request()).json();
    if (!dialog.open || !workspace.hidden) return;
    upload.querySelector("button").disabled = !enabled;
    if (!enabled) setStatus("服务尚未配置 MinerU。");
    list.replaceChildren();
    const queued = documents.filter(item => item.status === "queued").length;
    const running = documents.filter(item => ["parsing", "cleaning"].includes(item.status)
      || ["queued", "running"].includes(item.index_job?.status)).length;
    const queue = $("pdfReviewQueueSummary");
    queue.hidden = queued + running === 0;
    queue.textContent = `${running} 份处理中 · ${queued} 份排队等待`;
    let refreshDocuments = false;
    for (const item of documents) {
      const row = window.document.createElement("li");
      row.textContent = `${item.filename} · ${labels[item.status]}`;
      const index = item.index_job;
      if (index) row.append(` · ${index.status === "failed"
        ? `索引失败（${index.error_code}）` : indexStages[index.stage] || index.status}`);
      if (item.direct_index && item.has_active_index && !noticedDirectIndexes.has(item.document_id)) {
        noticedDirectIndexes.add(item.document_id);
        refreshDocuments = true;
      }
      appendParseProgress(row, item);
      if (item.status === "review" && item.cleaning_summary) {
        row.append(` · 初洗完成，标记 ${item.cleaning_summary.flagged} 块待核查`);
      }
      if (item.status === "failed") {
        row.append(` · ${item.error_code}`);
        if (enabled) addButton(row, "重试", async () => {
          await request(`/${item.document_id}/retry`, {method: "POST"});
          await loadList();
        });
      }
      if (item.status === "review" || item.status === "published") {
        const button = item.status === "review" ? "开始人工二次核查"
          : index?.status === "failed" ? "查看并重试索引" : "查看版本";
        addButton(row, button, async () => {
          await openReview(item.document_id);
        });
      }
      list.append(row);
    }
    if (refreshDocuments) {
      void loadDocuments();
      if (currentKnowledgeBaseId) void loadKnowledgeBaseDocuments();
    }
    if (queued || running) {
      clearTimeout(poll);
      poll = setTimeout(refreshList, 2000);
    }
  }

  function formatDuration(seconds) {
    return seconds >= 60 ? `${Math.floor(seconds / 60)} 分 ${seconds % 60} 秒` : `${seconds} 秒`;
  }

  function appendParseProgress(row, item) {
    const progress = item.parse_progress;
    if (!progress || item.status === "queued") return;
    const details = window.document.createElement("small");
    details.className = "pdf-review-parse-details";
    const fields = [];
    if (parseSteps[progress.step]) fields.push(parseSteps[progress.step]);
    if (progress.batch && progress.batch_total > 1) fields.push(`第 ${progress.batch}/${progress.batch_total} 批`);
    if (progress.pages_total) fields.push(`本批 ${progress.pages_processed}/${progress.pages_total} 页`);
    if (progress.step_percent != null) fields.push(`当前步骤 ${progress.step_percent}%`);
    if (progress.elapsed_seconds != null) fields.push(`已用时 ${formatDuration(progress.elapsed_seconds)}`);
    if (item.status === "parsing") {
      fields.push(progress.last_output_seconds == null ? "等待 MinerU 输出"
        : `最近输出 ${formatDuration(progress.last_output_seconds)}前`);
    }
    details.textContent = fields.join(" · ");
    row.append(details);
    if (progress.step_percent != null) {
      const bar = window.document.createElement("progress");
      bar.max = 100;
      bar.value = progress.step_percent;
      bar.setAttribute("aria-label", `${item.filename}当前步骤进度`);
      details.append(bar);
    }
  }

  function refreshList() {
    if (busy) {
      poll = setTimeout(refreshList, 2000);
    } else {
      void action(async () => {
        try {
          await loadList();
        } catch (error) {
          if (dialog.open && workspace.hidden) poll = setTimeout(refreshList, 2000);
          throw error;
        }
      });
    }
  }

  function addButton(row, label, callback) {
    const button = window.document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.onclick = () => action(callback);
    row.append(button);
  }

  async function openReview(id, index = 0) {
    const loaded = await (await request(`/${id}`)).json();
    if (!dialog.open) return;
    document = loaded;
    for (const block of document.blocks) block.block_ids = [block.block_id];
    selected = Math.min(index, document.blocks.length - 1);
    dirty = false;
    list.hidden = upload.hidden = true;
    $("pdfReviewQueueSummary").hidden = $("pdfReviewUploadErrors").hidden = true;
    workspace.hidden = false;
    $("pdfReviewFilename").textContent = document.filename;
    const published = document.status === "published";
    publish.hidden = $("pdfReviewSave").hidden = $("pdfReviewConfirmationLabel").hidden = published;
    confirmed.checked = false;
    publish.disabled = true;
    $("pdfReviewReopen").hidden = !published;
    $("pdfReviewIndexPanel").hidden = !published;
    $("pdfReviewAsk").hidden = true;
    const cleaning = document.cleaning_summary;
    summary.hidden = !cleaning;
    if (cleaning) summary.textContent = `规则初洗完成：${cleaning.blocks} 个内容块，整理 ${cleaning.normalized} 块，排除 ${cleaning.excluded} 块，标记复核 ${cleaning.flagged} 块。`;
    clearTimeout(indexPoll);
    if (published) {
      chunkStrategy.value = "standard";
      chunkStrategy.disabled = true;
      indexScope.replaceChildren(new Option("独立文档", ""),
        ...knowledgeBases.map(kb => new Option(kb.name, kb.kb_id)));
      indexButton.disabled = true;
      void loadIndexStatus(id, true);
    }
    setStatus(published ? `已发布版本 ${document.cleaned_revision_id}` : "请逐块对照原文，确认后再发布。");
    renderBlocks();
  }

  async function loadIndexStatus(id, selectActive = false) {
    try {
      const index = await (await request(`/${id}/index`)).json();
      if (!dialog.open || document?.document_id !== id || document.status !== "published") return;
      if (selectActive && index.active && [...indexScope.options].some(option => option.value === index.active.kb_id)) {
        indexScope.value = index.active.kb_id;
      }
      if (selectActive) {
        const pending = ["queued", "running", "failed"].includes(index.job?.status);
        if (pending && [...indexScope.options].some(option => option.value === index.job?.kb_id)) {
          indexScope.value = index.job.kb_id;
        }
        chunkStrategy.value = (pending ? index.job?.chunk_strategy : index.active?.chunk_strategy) || "standard";
      }
      renderIndexStatus(index);
    } catch (error) {
      if (document?.document_id === id) $("pdfReviewIndexStatus").textContent = error.message;
    }
  }

  function renderIndexStatus(index) {
    const {job, active} = index;
    const running = job?.status === "queued" || job?.status === "running";
    indexButton.disabled = !index.enabled || running;
    indexScope.disabled = !index.enabled || running;
    chunkStrategy.disabled = !index.enabled || running;
    indexButton.textContent = job?.status === "failed" ? "重试索引" : "建立 Milvus 索引";
    const revisionLabel = active?.cleaned_revision_id === document.cleaned_revision_id ? "当前版本" : "上一版本";
    $("pdfReviewAsk").hidden = !active;
    if (active && indexReady !== active.generation_id) {
      indexReady = active.generation_id;
      void loadDocuments();
      if (currentKnowledgeBaseId === active.kb_id) void loadKnowledgeBaseDocuments();
    }
    const strategyLabel = active?.chunk_strategy === "semantic" ? "语义增强切分" : "标准切分";
    const activeText = active ? `${revisionLabel}生效索引：${strategyLabel}，${active.parent_count} 个父块，${active.child_count} 个子块` : "";
    const jobText = job?.status === "failed" ? `失败（${job.error_code}）` : indexStages[job?.stage];
    $("pdfReviewIndexStatus").textContent = [
      index.enabled ? jobText : index.configuration_error, activeText,
    ].filter(Boolean).join(" · ");
    clearTimeout(indexPoll);
    if (running) {
      const id = document.document_id;
      indexPoll = setTimeout(() => void loadIndexStatus(id), 2000);
    }
  }

  function renderBlocks() {
    blockSelect.replaceChildren(...document.blocks.map((block, index) => new Option(
      `${index + 1}. 第 ${block.source_anchors[0].page} 页 · ${block.excluded ? "已排除 · " : ""}${block.text.slice(0, 40) || block.block_type}`,
      index,
    )));
    blockSelect.selectedIndex = selected;
    const block = document.blocks[selected];
    const editable = document.status === "review";
    type.value = block.block_type;
    level.value = block.heading_level || 1;
    text.value = block.text;
    table.value = block.table_html;
    excluded.checked = block.excluded;
    for (const input of [type, level, text, table, excluded]) input.disabled = !editable;
    $("pdfReviewUp").disabled = !editable || selected === 0;
    const next = document.blocks[selected + 1];
    $("pdfReviewDown").disabled = !editable || !next;
    $("pdfReviewMerge").disabled = !editable || !next || block.excluded || next.excluded
      || block.block_type === "table" || next.block_type === "table";
    $("pdfReviewFlags").textContent = block.flags.map(flag => flags[flag]).filter(Boolean).join("、");
    anchorSelect.replaceChildren(...block.source_anchors.map((anchor, index) =>
      new Option(`第 ${anchor.page} 页 · ${anchor.source_block_id}`, index)));
    renderTable();
    void loadPreview();
  }

  function renderTable() {
    $("pdfReviewLevelLabel").hidden = type.value !== "heading";
    $("pdfReviewTablePanel").hidden = type.value !== "table";
    const preview = $("pdfReviewTablePreview");
    preview.replaceChildren();
    if (type.value !== "table" || !table.value) return;
    // Template contents stay inert. Recreate only rows/cells with plain text.
    const template = window.document.createElement("template");
    template.innerHTML = table.value;
    const output = window.document.createElement("table");
    for (const row of template.content.querySelectorAll("tr")) {
      const target = output.insertRow();
      for (const cell of row.cells) {
        const copy = target.insertCell();
        copy.textContent = cell.textContent;
        copy.colSpan = Math.min(cell.colSpan, 100);
        copy.rowSpan = Math.min(cell.rowSpan, 100);
      }
    }
    if (output.rows.length) preview.append(output);
  }

  async function loadPreview() {
    previewRequest?.abort();
    const controller = new AbortController();
    previewRequest = controller;
    const anchor = document.blocks[selected].source_anchors[anchorSelect.selectedIndex];
    highlight.hidden = true;
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = "";
    image.removeAttribute("src");
    try {
      const response = await request(`/${document.document_id}/pages/${anchor.page}`, {signal: controller.signal});
      const png = await response.blob();
      if (controller.signal.aborted) return;
      imageUrl = URL.createObjectURL(png);
      image.onload = () => {
        if (controller.signal.aborted) return;
        const scroller = image.closest(".pdf-review-page-scroll");
        const top = (anchor.bbox?.[1] || 0) / 1000 * image.clientHeight;
        scroller.scrollTop = Math.max(0, top - scroller.clientHeight / 3);
      };
      image.src = imageUrl;
      image.alt = `PDF 原文第 ${anchor.page} 页`;
      if (anchor.bbox) {
        const [x, y, right, bottom] = anchor.bbox;
        Object.assign(highlight.style, {
          left: `${x / 10}%`, top: `${y / 10}%`,
          width: `${(right - x) / 10}%`, height: `${(bottom - y) / 10}%`,
        });
        highlight.hidden = false;
      }
    } catch (error) {
      if (!controller.signal.aborted) setStatus(error.message);
    }
  }

  function captureBlock() {
    if (document?.status !== "review") return;
    Object.assign(document.blocks[selected], {
      block_type: type.value, text: text.value, table_html: table.value,
      heading_level: type.value === "heading" ? Math.min(6, Math.max(1, Math.trunc(Number(level.value)) || 1)) : null,
      excluded: excluded.checked,
    });
  }

  function markDirty() {
    dirty = true;
    confirmed.checked = false;
    publish.disabled = true;
  }

  function moveBlock(delta) {
    captureBlock();
    const [block] = document.blocks.splice(selected, 1);
    selected += delta;
    document.blocks.splice(selected, 0, block);
    markDirty();
    renderBlocks();
  }

  async function saveDraft() {
    captureBlock();
    if (!dirty) return;
    const blocks = document.blocks.map(({block_ids, block_type, text, table_html, heading_level, excluded}) =>
      ({block_ids, block_type, text, table_html, heading_level, excluded}));
    const saved = await (await jsonRequest(`/${document.document_id}/draft`, "PUT", {
      version: document.version, blocks,
    })).json();
    document = saved;
    for (const block of document.blocks) block.block_ids = [block.block_id];
    dirty = false;
    renderBlocks();
  }

  function leaveWorkspace() {
    clearTimeout(indexPoll);
    previewRequest?.abort();
    if (imageUrl) URL.revokeObjectURL(imageUrl);
    imageUrl = "";
    image.removeAttribute("src");
    dirty = false;
    document = null;
    workspace.hidden = true;
    summary.hidden = true;
    list.hidden = upload.hidden = false;
  }

  $("openPdfReviews").onclick = () => action(async () => {
    if (!dialog.open) dialog.showModal();
    setStatus("");
    await loadList();
  });
  upload.onsubmit = event => {
    event.preventDefault();
    void action(async () => {
      const input = upload.elements.namedItem("file");
      const files = [...input.files];
      const errors = $("pdfReviewUploadErrors");
      errors.replaceChildren();
      errors.hidden = true;
      const failed = new DataTransfer();
      const button = upload.querySelector("button");
      button.disabled = input.disabled = true;
      try {
        for (const [index, file] of files.entries()) {
          setStatus(`正在提交第 ${index + 1}/${files.length} 份：${file.name}`);
          const body = new FormData();
          body.append("file", file);
          try {
            await request("", {method: "POST", body});
          } catch (error) {
            failed.items.add(file);
            const row = window.document.createElement("li");
            row.textContent = `${file.name} · ${error.message}`;
            errors.append(row);
          }
        }
        input.files = failed.files;
      } finally {
        button.disabled = input.disabled = false;
      }
      errors.hidden = failed.files.length === 0;
      setStatus(`已提交 ${files.length - failed.files.length}/${files.length} 份。`
        + (errors.hidden ? "可在下方查看各文件的处理进度。" : "失败文件保留在选择框中，可重新提交。"));
      await loadList();
    });
  };
  $("pdfReviewBack").onclick = () => action(async () => {
    if (dirty && !window.confirm("放弃未保存的修改？")) return;
    leaveWorkspace();
    setStatus("");
    await loadList();
  });
  const shouldKeepOpen = () => busy || (dirty && !window.confirm("放弃未保存的修改？"));
  dialog.querySelector('form[method="dialog"]').onsubmit = event => {
    if (shouldKeepOpen()) event.preventDefault();
  };
  dialog.oncancel = event => {
    if (shouldKeepOpen()) event.preventDefault();
  };
  dialog.onclose = () => {
    clearTimeout(poll);
    leaveWorkspace();
  };
  blockSelect.onchange = () => {
    captureBlock();
    selected = blockSelect.selectedIndex;
    renderBlocks();
  };
  anchorSelect.onchange = () => void loadPreview();
  for (const input of [type, level, text, table, excluded]) {
    input.oninput = () => {
      markDirty();
      if (input === type || input === table) renderTable();
      if (input === excluded || input === type) {
        captureBlock();
        renderBlocks();
      }
    };
  }
  $("pdfReviewUp").onclick = () => moveBlock(-1);
  $("pdfReviewDown").onclick = () => moveBlock(1);
  $("pdfReviewMerge").onclick = () => {
    captureBlock();
    const block = document.blocks[selected];
    const [next] = document.blocks.splice(selected + 1, 1);
    block.block_ids.push(...next.block_ids);
    block.source_anchors.push(...next.source_anchors);
    block.text = [block.text, next.text].filter(Boolean).join("\n\n");
    block.flags = [...new Set([...block.flags, ...next.flags])];
    markDirty();
    renderBlocks();
  };
  $("pdfReviewSave").onclick = () => action(async () => {
    await saveDraft();
    setStatus("草稿已保存。");
  });
  confirmed.onchange = () => { publish.disabled = !confirmed.checked; };
  publish.onclick = () => action(async () => {
    if (!confirmed.checked) return;
    await saveDraft();
    const id = document.document_id;
    await jsonRequest(`/${id}/publish`, "POST", {version: document.version, confirmed: true});
    await openReview(id, selected);
  });
  $("pdfReviewReopen").onclick = () => action(async () => {
    const id = document.document_id;
    await jsonRequest(`/${id}/draft`, "POST", {version: document.version});
    await openReview(id, selected);
  });
  indexButton.onclick = () => action(async () => {
    const index = await (await jsonRequest(`/${document.document_id}/index`, "POST", {
      cleaned_revision_id: document.cleaned_revision_id, kb_id: indexScope.value, chunk_strategy: chunkStrategy.value,
    })).json();
    renderIndexStatus(index);
  });
  $("pdfReviewAsk").onclick = () => action(async () => {
    const id = document.document_id;
    dialog.close();
    await loadDocuments();
    await selectDocument(id);
    await startNewConversation();
  });
})();
