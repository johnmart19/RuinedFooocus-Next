import { useRef, useState, type DragEvent } from "react";
import { acceptsFile, carriesFiles } from "@/lib/fileDrop";

/**
 * Drag-and-drop for one field. A drop here fills only this field: it is marked
 * handled, so the page-wide "drop an image to edit it" shortcut leaves it alone.
 * Files of the wrong type are refused with ``onRefuse``; of several files the
 * first that fits is used.
 */
export function useFileDrop({
  accept,
  onFile,
  onRefuse,
  disabled = false,
}: {
  accept: string;
  onFile: (file: File) => void;
  onRefuse: (file: File) => void;
  disabled?: boolean;
}) {
  const [dragging, setDragging] = useState(false);
  // Entering a child fires dragleave on the parent: count enters and leaves.
  const depth = useRef(0);

  const handlers = {
    onDragEnter: (event: DragEvent) => {
      if (disabled || !carriesFiles(event.dataTransfer?.types)) return;
      event.preventDefault();
      depth.current += 1;
      setDragging(true);
    },
    onDragOver: (event: DragEvent) => {
      if (disabled || !carriesFiles(event.dataTransfer?.types)) return;
      event.preventDefault();
      event.dataTransfer.dropEffect = "copy";
    },
    onDragLeave: () => {
      depth.current = Math.max(0, depth.current - 1);
      if (depth.current === 0) setDragging(false);
    },
    onDrop: (event: DragEvent) => {
      if (disabled || !carriesFiles(event.dataTransfer?.types)) return;
      event.preventDefault();
      event.stopPropagation();
      depth.current = 0;
      setDragging(false);
      const files = Array.from(event.dataTransfer.files ?? []);
      const file = files.find((item) => acceptsFile(accept, item));
      if (file) onFile(file);
      else if (files[0]) onRefuse(files[0]);
    },
  };
  return { dragging, handlers };
}
