// The outline on the left, shown or hidden with the ☰ button and remembered (over the page on phones);
// the light or dark toggle on the pages without site.js (#themebtn; site.js handles .theme)
const narrow = matchMedia("(max-width: 900px)");
const store = (k, v) => { try { return v === undefined ? localStorage.getItem(k) : localStorage.setItem(k, v); } catch (e) { return null; } };
const navbtn = document.getElementById("navbtn");
const setNav = open => { document.body.classList.toggle("nav-closed", !open); navbtn.setAttribute("aria-expanded", open); };
if (navbtn) setNav(narrow.matches ? false : store("nav") !== "closed");
if (navbtn) navbtn.onclick = () => {
  const open = document.body.classList.contains("nav-closed");
  setNav(open);
  if (!narrow.matches) store("nav", open ? "open" : "closed");
};
document.getElementById("themebtn")?.addEventListener("click", () => {
  const root = document.documentElement;
  const dark = root.dataset.theme ? root.dataset.theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  root.dataset.theme = dark ? "light" : "dark";
  store("theme", root.dataset.theme);
});
