# Chat assistants

An assistant is a name, a set of instructions for the model and an optional picture. Choose one in the bar above the
conversation. **General chat** has no instructions.

## Make and change assistants

- **+** opens **Create new assistant**. Enter a **Name** and **System instructions**, add an **Avatar (optional)** and
  click **Save**.
- The pencil opens **Edit assistant**. It appears for assistants you made and for General chat; bundled assistants and
  character cards cannot be edited.
- **Delete**, in the edit window, removes an assistant you made, after asking.
- **Use for new chats at startup**, in the edit window, makes an assistant the one Chat starts with.

Saving keeps the conversation, the message you are writing and the loaded model, and selects the saved assistant. The
selected assistant's instructions apply from the next message. Two assistants may have the same name.
General chat can be renamed but not deleted. Without a picture of its own an assistant shows the General chat image.
Guests cannot use Chat or save assistants.

Names and instructions you save stay as you typed them when you change the app's language.

## Where they are kept

Your assistants are `assistants/<stable_id>/info.json` in the data folder; the ID does not depend on the name. Bundled
ones are under `ruinedfooocus/resources/assistants`. SillyTavern character cards and folders in `chatbots` are listed
too; a damaged card is skipped. Do not edit these files in another program while RF saves them.

A bundled assistant or a character card can bring notes (`embed` in `info.json`: `["text", "..."]` or
`["file", "path"]` inside the application or data folder). They go to the model whole with the instructions, up to
8,000 characters together; a longer note is left out. For your own assistants write everything in the instructions.

If an assistant changed on disk after you opened **Edit assistant**, saving asks you to open it again.

## Attachments and media

The buttons are in the message box; the ones marked "menu" are under **More options** (the three dots).

- **Attach document** takes text, PDF and DOCX files: see [Local text attachments](chat-preparation.md#local-text-attachments).
- **Attach image**, **Attach latest generated image** (menu) and **Attach image from Gallery** (menu) add pictures.
- **Can make: ...** opens the list of what Chat may do. **Image**, **Video**, **3D** and **Audio** let Chat make each kind
  when you ask. With **Draft only** Chat writes the image prompt and you send it to Images with **Apply prompt to
  Images**. With **Vision** on, the model looks at attached pictures. With **Review** on, it checks what it made.

Chat shows code as text with a **Copy** button; it does not run code.

## Sampling and reasoning

**Chat settings → Replies** sets **Temperature**, **Max tokens** and **Reasoning** (Auto, Low, Medium, High) for this
conversation. **Sampling**, below them, has Top P, Top K, Min P and **Repeat penalty**. The model's reasoning shows in a folded **Thinking
process** box; folding it does not stop the model from reasoning.

**Settings → Hardware & Runtime → Chat** holds the lasting choices:

- **Use GGUF model sampling defaults** uses the sampling values the model's publisher recommends. Values you set
  yourself, also 0, take priority over them.
- **Reasoning defaults** has a mode (Auto, Off, On) and an effort for Chat, and separately for prompt rewriting.
  **Auto** leaves it to the model's template. Not every model can switch reasoning: GPT-OSS has Low, Medium and High
  but no Off. An effort a model does not support is refused with the reason.

Publisher advice is used only for a file RF can identify by its content, not by its name. Another quantization uses the
same advice when it comes from the same reviewed repository revision and has the same architecture.

## For developers

`features/chat/assistants.py` lists and saves assistants, `frontend/src/pages/ChatPage.tsx` holds the page, and
`features/chat/llama_models.py` the weights. Saves are written atomically through `core.config_io.save_json` under a process lock.
An edit carries the SHA-256 of the file it opened. Check with:

```sh
python tools/check_cpu.py
```
