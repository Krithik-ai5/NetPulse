from winotify import Notification, audio

toast = Notification(
    app_id="NetPulse",
    title="NetPulse test alert",
    msg="High risk: repeated connections to an unknown server (test message).",
    duration="short",
)
toast.set_audio(audio.Default, loop=False)
toast.show()
print("Toast sent")