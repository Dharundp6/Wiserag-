/* SkillScan — frontend JavaScript */

"use strict";

// ---------------------------------------------------------------------------
// File upload drag-and-drop
// ---------------------------------------------------------------------------

(function initUpload() {
  const uploadArea = document.getElementById("upload-area");
  const fileInput = document.getElementById("file-input");
  const filenameDisplay = document.getElementById("filename-display");
  const uploadForm = document.getElementById("upload-form");
  const submitBtn = document.getElementById("submit-btn");

  if (!uploadArea || !fileInput) return;

  // Display filename when file is selected via click
  fileInput.addEventListener("change", function () {
    const file = fileInput.files[0];
    if (file && filenameDisplay) {
      filenameDisplay.textContent = file.name;
    }
  });

  // Drag events
  ["dragenter", "dragover"].forEach(function (eventName) {
    uploadArea.addEventListener(eventName, function (e) {
      e.preventDefault();
      e.stopPropagation();
      uploadArea.classList.add("drag-over");
    });
  });

  ["dragleave", "drop"].forEach(function (eventName) {
    uploadArea.addEventListener(eventName, function (e) {
      e.preventDefault();
      e.stopPropagation();
      uploadArea.classList.remove("drag-over");
    });
  });

  uploadArea.addEventListener("drop", function (e) {
    const files = e.dataTransfer && e.dataTransfer.files;
    if (files && files.length > 0) {
      // Assign dropped file to the file input
      const dt = new DataTransfer();
      dt.items.add(files[0]);
      fileInput.files = dt.files;
      if (filenameDisplay) {
        filenameDisplay.textContent = files[0].name;
      }
    }
  });

  // Show spinner on form submit
  if (uploadForm && submitBtn) {
    uploadForm.addEventListener("submit", function () {
      if (!fileInput.files || fileInput.files.length === 0) return;
      submitBtn.disabled = true;
      submitBtn.innerHTML = '<span class="spinner"></span>Analysing…';
    });
  }
})();

// ---------------------------------------------------------------------------
// Chat interface
// ---------------------------------------------------------------------------

(function initChat() {
  const chatWindow = document.getElementById("chat-window");
  const chatInput = document.getElementById("chat-input");
  const chatForm = document.getElementById("chat-form");
  const sendBtn = document.getElementById("send-btn");

  if (!chatWindow || !chatInput || !chatForm) return;

  function appendBubble(text, role) {
    const bubble = document.createElement("div");
    bubble.className = "chat-bubble " + role;
    bubble.textContent = text;
    chatWindow.appendChild(bubble);
    chatWindow.scrollTop = chatWindow.scrollHeight;
  }

  function setBusy(busy) {
    if (sendBtn) sendBtn.disabled = busy;
    chatInput.disabled = busy;
    if (busy) {
      sendBtn.innerHTML = '<span class="spinner"></span>';
    } else {
      sendBtn.textContent = "Send";
      chatInput.focus();
    }
  }

  async function sendMessage() {
    const message = chatInput.value.trim();
    if (!message) return;

    chatInput.value = "";
    appendBubble(message, "user");
    setBusy(true);

    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: message }),
      });

      if (!response.ok) {
        throw new Error("Server error " + response.status);
      }

      const data = await response.json();
      appendBubble(data.reply || "No response received.", "bot");
    } catch (err) {
      appendBubble("Error: " + err.message, "bot");
    } finally {
      setBusy(false);
    }
  }

  // Submit on button click
  chatForm.addEventListener("submit", function (e) {
    e.preventDefault();
    sendMessage();
  });

  // Submit on Enter (but not Shift+Enter)
  chatInput.addEventListener("keydown", function (e) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      sendMessage();
    }
  });
})();

// ---------------------------------------------------------------------------
// Generate page — dynamic entry sections (experience, education, projects)
// ---------------------------------------------------------------------------

(function initDynamicSections() {
  function addEntry(containerId, templateFn) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const addBtn = container.parentElement
      ? container.parentElement.querySelector(".add-entry-btn")
      : null;

    function appendEntry() {
      const index = container.querySelectorAll(".entry-block").length;
      const block = document.createElement("div");
      block.className = "entry-block";
      block.innerHTML = templateFn(index);
      container.appendChild(block);

      // Wire remove button
      const removeBtn = block.querySelector(".remove-entry-btn");
      if (removeBtn) {
        removeBtn.addEventListener("click", function () {
          block.remove();
        });
      }
    }

    // Initial entry
    if (container.querySelectorAll(".entry-block").length === 0) {
      appendEntry();
    }

    if (addBtn) {
      addBtn.addEventListener("click", appendEntry);
    }
  }

  // Experience template
  addEntry("experience-container", function () {
    return `
      <button type="button" class="remove-entry-btn" title="Remove">&times;</button>
      <div class="form-row">
        <div class="form-group">
          <label class="form-label">Job Title</label>
          <input type="text" name="exp_title" class="form-input" placeholder="Software Engineer">
        </div>
        <div class="form-group">
          <label class="form-label">Company</label>
          <input type="text" name="exp_company" class="form-input" placeholder="Acme Corp">
        </div>
      </div>
      <div class="form-group">
        <label class="form-label">Dates</label>
        <input type="text" name="exp_dates" class="form-input" placeholder="Jan 2022 – Present">
      </div>
      <div class="form-group">
        <label class="form-label">Description</label>
        <textarea name="exp_description" class="form-textarea" placeholder="Key responsibilities and achievements…"></textarea>
      </div>
    `;
  });

  // Education template
  addEntry("education-container", function () {
    return `
      <button type="button" class="remove-entry-btn" title="Remove">&times;</button>
      <div class="form-row">
        <div class="form-group">
          <label class="form-label">Degree</label>
          <input type="text" name="edu_degree" class="form-input" placeholder="BSc Computer Science">
        </div>
        <div class="form-group">
          <label class="form-label">Institution</label>
          <input type="text" name="edu_institution" class="form-input" placeholder="University of Edinburgh">
        </div>
      </div>
      <div class="form-row">
        <div class="form-group">
          <label class="form-label">Dates</label>
          <input type="text" name="edu_dates" class="form-input" placeholder="2018 – 2022">
        </div>
        <div class="form-group">
          <label class="form-label">Grade / GPA</label>
          <input type="text" name="edu_grade" class="form-input" placeholder="First Class / 3.9">
        </div>
      </div>
    `;
  });

  // Projects template
  addEntry("projects-container", function () {
    return `
      <button type="button" class="remove-entry-btn" title="Remove">&times;</button>
      <div class="form-group">
        <label class="form-label">Project Name</label>
        <input type="text" name="proj_name" class="form-input" placeholder="Open-source CLI tool">
      </div>
      <div class="form-group">
        <label class="form-label">Description</label>
        <textarea name="proj_description" class="form-textarea" placeholder="Brief description and tech stack…"></textarea>
      </div>
    `;
  });
})();

// ---------------------------------------------------------------------------
// Generate form — loading state on submit
// ---------------------------------------------------------------------------

(function initGenerateForm() {
  const form = document.getElementById("generate-form");
  const submitBtn = document.getElementById("generate-submit-btn");
  if (!form || !submitBtn) return;

  form.addEventListener("submit", function () {
    submitBtn.disabled = true;
    submitBtn.innerHTML = '<span class="spinner"></span>Generating…';
  });
})();

// ---------------------------------------------------------------------------
// Smooth scroll for anchor links
// ---------------------------------------------------------------------------

document.querySelectorAll('a[href^="#"]').forEach(function (anchor) {
  anchor.addEventListener("click", function (e) {
    const target = document.querySelector(anchor.getAttribute("href"));
    if (target) {
      e.preventDefault();
      target.scrollIntoView({ behavior: "smooth" });
    }
  });
});
