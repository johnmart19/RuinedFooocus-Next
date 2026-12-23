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

// In a field for whole numbers "2.5" is 2: with only the dot dropped it became 25 pictures.
let fractionOf: EventTarget | null = null;
document.addEventListener("beforeinput", (event) => {
  const field = event.target;
  if (!(field instanceof HTMLInputElement) || field.type !== "number") return;
  if (field.step === "any" || !Number.isInteger(Number(field.step || 1))) return;
  if (event.data && /[.,]/.test(event.data) && event.inputType === "insertText") {
    event.preventDefault();
    const whole = event.data.split(/[.,]/)[0];
    if (whole) document.execCommand("insertText", false, whole);
    // 0 images means "until Stop": 0.9 is a slip for one, not a wish for that.
    if (field.dataset.rfField === "imageNumber" && Number(field.value) === 0) {
      field.select();
      document.execCommand("insertText", false, "1");
    }
    fractionOf = field;
  } else if (fractionOf === field && event.inputType === "insertText") {
    event.preventDefault();
  } else {
    fractionOf = null;
  }
});
document.addEventListener("focusout", () => {
  fractionOf = null;
});

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <App />
  </React.StrictMode>,
);
