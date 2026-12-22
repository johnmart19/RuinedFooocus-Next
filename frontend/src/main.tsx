import React from "react";
import ReactDOM from "react-dom/client";
import App from "./App";
import "./styles/index.css";

// React leaves the text of a number field alone while its value is the same number, so
// typing into a cleared field (which shows 0) read "0832". Runs after React's own handler.
document.addEventListener("input", (event) => {
  const field = event.target;
  if (field instanceof HTMLInputElement && field.type === "number" && /^-?0+\d/.test(field.value)) {
    field.value = field.value.replace(/^(-?)0+(?=\d)/, "$1");
  }
});

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
