# ----------------------------- Interactive chat ------------------------------
if not DISTRIBUTED:
    print("\nTraining and tests are complete. Chat with HyperArc-v1 below.")
    print("Try: 'What is a language model?' or 'Give me a Python hello world program.'")
    chat_history = widgets.Output()
    chat_input = widgets.Text(placeholder="Ask HyperArc-v1…", description="You:", layout=widgets.Layout(width="75%"))
    send_button = widgets.Button(description="Send", button_style="primary", icon="paper-plane")
    clear_button = widgets.Button(description="Clear", icon="trash")
    busy = widgets.HTML()


    def on_send(_):
        question = chat_input.value.strip()
        if not question:
            return
        chat_input.value = ""
        send_button.disabled = True
        busy.value = "<i>Generating response…</i>"
        try:
            answer = get_reply(question)
            with chat_history:
                display(HTML(
                    "<div style='padding:9px;margin:6px 0;background:#e8f1ff;border-radius:8px;color:#111'>"
                    f"<b>You</b><br>{html.escape(question)}</div>"
                    "<div style='padding:9px;margin:6px 0;background:#f2f2f2;border-radius:8px;color:#111'>"
                    f"<b>HyperArc-v1</b><br>{html.escape(answer).replace(chr(10), '<br>')}</div>"
                ))
        except Exception as exc:
            with chat_history:
                print(f"Generation error: {exc}")
        finally:
            send_button.disabled = False
            busy.value = ""


    def on_clear(_):
        chat_history.clear_output()


    send_button.on_click(on_send)
    clear_button.on_click(on_clear)
    chat_input.on_submit(on_send)
    display(widgets.VBox([widgets.HBox([chat_input, send_button, clear_button]), busy, chat_history]))

    print(f"\nCheckpoint saved at: {SAVE_PATH}")
    print(f"Latest resumable state: {LATEST_PATH}")
    print(f"Environment mode: {'Google Colab compatibility ON' if COLAB_MODE else 'portable non-Colab'}")
    print(f"Run directory: {RUN_DIR}")
    print("Artifacts are saved to the configured run directory; the trainer does not delete your data or automatically download files.")
