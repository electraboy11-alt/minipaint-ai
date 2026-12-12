# İşçi ajanlar için kurallar (OpenCode ve benzerleri)

Bu depoda çalışan her kod ajanı `.clinerules` dosyasındaki kuralların hepsine uyar. Önce onu oku.
Tek fark dal adı: OpenCode `cline/<görev-adı>` yerine `opencode/<görev-adı>` dalında çalışır.

- Görevler `docs/workers/queue.md` içinde; rapor `docs/workers/<görev-adı>.md`, şablon `docs/workers/rapor-sablonu.md`.
- Dosya bulmak için önce `docs/repo_map.md`'ye bak; bütün depoyu baştan okuma (token sınırı var).
- `.clineignore` içindeki dosyaları (anahtarlar, ayar ve sonuç dosyaları, modeller) okuma; OpenCode o listeyi kendiliğinden uygulamaz, kural yine geçerli.
- `claude/python-backend` ve `master` dallarına commit, merge ya da push yapma.
