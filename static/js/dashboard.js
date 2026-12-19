/* ==========================================================================
   ReliefIQ AI — Shared Frontend Utilities & Command-Center Scripts
   ========================================================================== */

window.ReliefIQ = (() => {
  const formatNumber = (val) => {
    const num = Number(val);
    if (!Number.isFinite(num)) return "0";
    return Math.round(num).toLocaleString("en-US");
  };

  const escapeHtml = (str) => {
    if (str === null || str === undefined) return "";
    return String(str)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  };

  const priorityBadgeClass = (priority) => {
    switch ((priority || "").toLowerCase()) {
      case "critical": return "badge-critical";
      case "high": return "badge-high";
      case "medium": return "badge-medium";
      case "low": return "badge-low";
      default: return "badge-sufficient";
    }
  };

  const statusBadgeClass = (status) => {
    switch ((status || "").toUpperCase()) {
      case "SHORTAGE": return "badge-shortage";
      case "SURPLUS": return "badge-surplus";
      default: return "badge-balanced";
    }
  };

  const coverageColor = (pct) => {
    const v = Number(pct) || 0;
    if (v <= 50) return "#dc2626";
    if (v <= 70) return "#d97706";
    if (v < 90) return "#2563eb";
    return "#059669";
  };

  const priorityColor = (priority) => {
    switch ((priority || "").toLowerCase()) {
      case "critical": return "#dc2626";
      case "high": return "#d97706";
      case "medium": return "#2563eb";
      case "low": return "#64748b";
      default: return "#059669";
    }
  };

  const showToast = (message, variant = "primary") => {
    const container = document.getElementById("reliefToastContainer");
    if (!container) return;

    const iconMap = {
      success: "fa-circle-check",
      danger: "fa-circle-exclamation",
      warning: "fa-triangle-exclamation",
      primary: "fa-circle-info",
    };
    const toastEl = document.createElement("div");
    toastEl.className = `toast align-items-center text-bg-${variant} border-0 shadow-sm`;
    toastEl.setAttribute("role", "alert");
    toastEl.innerHTML = `
      <div class="d-flex">
        <div class="toast-body d-flex align-items-center gap-2">
          <i class="fa-solid ${iconMap[variant] || iconMap.primary}"></i>
          <span>${escapeHtml(message)}</span>
        </div>
        <button type="button" class="btn-close btn-close-white me-2 m-auto" data-bs-dismiss="toast" aria-label="Close"></button>
      </div>`;
    container.appendChild(toastEl);
    const toast = new bootstrap.Toast(toastEl, { delay: 3800 });
    toast.show();
    toastEl.addEventListener("hidden.bs.toast", () => toastEl.remove());
  };

  const fetchJson = async (url, options = {}) => {
    const res = await fetch(url, {
      headers: { "Content-Type": "application/json", ...(options.headers || {}) },
      ...options,
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      throw new Error(data.error || `Request failed (${res.status})`);
    }
    return data;
  };

  const initSidebar = () => {
    const sidebar = document.getElementById("appSidebar");
    const backdrop = document.getElementById("sidebarBackdrop");
    const toggleBtn = document.getElementById("sidebarToggleBtn");
    if (!sidebar || !backdrop || !toggleBtn) return;

    const closeSidebar = () => {
      sidebar.classList.remove("open");
      backdrop.classList.remove("show");
    };
    toggleBtn.addEventListener("click", () => {
      sidebar.classList.toggle("open");
      backdrop.classList.toggle("show");
    });
    backdrop.addEventListener("click", closeSidebar);
  };

  const chartDefaults = () => {
    if (typeof Chart === "undefined") return;
    Chart.defaults.font.family = '"Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif';
    Chart.defaults.font.size = 11.5;
    Chart.defaults.color = "#475569";
    Chart.defaults.plugins.legend.labels.boxWidth = 10;
    Chart.defaults.plugins.legend.labels.boxHeight = 10;
    Chart.defaults.plugins.legend.labels.usePointStyle = true;
  };

  document.addEventListener("DOMContentLoaded", () => {
    initSidebar();
    chartDefaults();
  });

  return {
    formatNumber,
    escapeHtml,
    priorityBadgeClass,
    statusBadgeClass,
    coverageColor,
    priorityColor,
    showToast,
    fetchJson,
  };
})();
