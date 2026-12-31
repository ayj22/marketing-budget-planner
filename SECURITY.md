# Security

This is a demonstration project on generated data.

**What leaves your computer when you run it yourself**: Nothing from your file. With a key, a question to Ask Scout AI goes to the OpenAI API together with the figures on the page. Without a key nothing is sent.

**Files**: they are limited in size and rows, checked column by column, and kept only in your visit. Text from a file or a model is shown as text, never as markup. Downloaded cells cannot run as formulas.

**Key**: it is read from the environment or a `.env` file that git ignores. It is sent over HTTPS only, and messages of the provider are never shown.

**The live demo**: it runs on Streamlit's public hosting with generated data and no key. A file you send there goes to that server and is kept in memory for your visit only. For real data, run your own copy.

**Known limits**: there is no sign-in. Do not put a copy with real data on a network without one in front of it.

**Checks**: CI looks for secrets in the whole history, for known faults in dependencies and for risky code, on every push and once a week.

Report a problem by opening a private security advisory on the repository.
