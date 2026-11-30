"use strict"; // Runs before first paint so the page does not flash.
document.documentElement.dataset.theme = localStorage.theme === "dark" ? "dark" : "light";
