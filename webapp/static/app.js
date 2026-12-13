// webapp/static/app.js
// Simple filtering (product name / category) and copying video prompts.

document.addEventListener("DOMContentLoaded", () => {
  const searchInput = document.getElementById("search");
  const tickets = Array.from(document.querySelectorAll(".ticket"));
  const eliminated = Array.from(document.querySelectorAll(".elim"));
  const countEl = document.getElementById("visibleCount");

  if (searchInput) {
    searchInput.addEventListener("input", () => {
      const q = searchInput.value.trim().toLowerCase();
      let visible = 0;
      tickets.forEach((t) => {
        const matches =
          !q ||
          t.dataset.name.includes(q) ||
          t.dataset.category.includes(q);
        t.style.display = matches ? "" : "none";
        if (matches) visible += 1;
      });
      eliminated.forEach((e) => {
        const matches = !q || e.dataset.name.includes(q) || e.dataset.category.includes(q);
        e.style.display = matches ? "" : "none";
      });
      if (countEl) countEl.textContent = `${visible} products shown`;
    });
  }

  document.querySelectorAll(".copybtn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const text = btn.dataset.copy || "";
      try {
        await navigator.clipboard.writeText(text);
        const original = btn.textContent;
        btn.textContent = "Copied ✓";
        btn.classList.add("copied");
        setTimeout(() => {
          btn.textContent = original;
          btn.classList.remove("copied");
        }, 1600);
      } catch (err) {
        btn.textContent = "Copy failed";
      }
    });
  });

  document.querySelectorAll(".outcome-row").forEach((row) => {
    const historyId = row.dataset.historyId;
    const statusEl = row.querySelector(".outcome-status");

    row.querySelectorAll(".outcome-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!historyId || historyId === "None") {
          if (statusEl) statusEl.textContent = "Record not found";
          return;
        }
        const outcome = btn.dataset.outcome;
        // If already active, clicking again resets it to 'untested' (toggle)
        const newOutcome = btn.classList.contains("active") ? "untested" : outcome;

        try {
          const res = await fetch("/api/outcome", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ history_id: parseInt(historyId, 10), outcome: newOutcome }),
          });
          const data = await res.json();
          if (data.ok) {
            row.querySelectorAll(".outcome-btn").forEach((b) => b.classList.remove("active"));
            if (newOutcome !== "untested") btn.classList.add("active");
            if (statusEl) {
              statusEl.textContent = "Saved ✓";
              setTimeout(() => (statusEl.textContent = ""), 1500);
            }
          } else if (statusEl) {
            statusEl.textContent = data.error || "Something went wrong";
          }
        } catch (err) {
          if (statusEl) statusEl.textContent = "Connection error";
        }
      });
    });
  });
});
