using System.Diagnostics;
using System.Drawing;
using System.Windows.Forms;

namespace FleetMinerLauncher;

internal static class Program
{
    [STAThread]
    private static void Main()
    {
        ApplicationConfiguration.Initialize();
        var releaseRoot = AppContext.BaseDirectory;
        var launcher = Path.Combine(releaseRoot, "System_Core", "LAUNCH_APP.bat");
        var statusPath = Path.Combine(releaseRoot, "System_Core", "runtime", "logs", "launcher-status.txt");
        if (!File.Exists(launcher))
        {
            MessageBox.Show("Không tìm thấy thành phần khởi động Fleet Miner. Vui lòng cài lại ứng dụng.", "Fleet Miner", MessageBoxButtons.OK, MessageBoxIcon.Error);
            return;
        }

        try
        {
            Directory.CreateDirectory(Path.GetDirectoryName(statusPath)!);
            File.Delete(statusPath);
            var form = new StartupForm();
            var application = new ApplicationContext(form);
            var launcherProcess = Process.Start(new ProcessStartInfo
            {
                FileName = Environment.GetEnvironmentVariable("ComSpec") ?? "cmd.exe",
                Arguments = $"/d /s /c \"\"{launcher}\"\"",
                WorkingDirectory = Path.GetDirectoryName(launcher)!,
                UseShellExecute = false,
                CreateNoWindow = true,
                WindowStyle = ProcessWindowStyle.Hidden,
                Environment = { ["FLEET_MINER_LAUNCH_STATUS"] = statusPath },
            });
            if (launcherProcess is null)
            {
                form.ShowFailure("Không thể khởi động Fleet Miner.");
                Application.Run(application);
                return;
            }

            launcherProcess.EnableRaisingEvents = true;
            launcherProcess.Exited += (_, _) => form.BeginInvoke(() =>
            {
                var failed = launcherProcess.ExitCode != 0 && !form.UiOpened;
                launcherProcess.Dispose();
                TryDelete(statusPath);
                if (failed) form.ShowFailure("Không thể khởi động Fleet Miner. Xem runtime\\logs\\startup.log để biết thêm chi tiết.");
                else application.ExitThread();
            });
            form.StatusPath = statusPath;
            form.Show();
            Application.Run(application);
        }
        catch (Exception exception)
        {
            MessageBox.Show($"Không thể khởi động Fleet Miner.\n\n{exception.Message}", "Fleet Miner", MessageBoxButtons.OK, MessageBoxIcon.Error);
        }
    }

    private static void TryDelete(string path)
    {
        try { File.Delete(path); } catch { }
    }
}

internal sealed class StartupForm : Form
{
    private readonly Label _stage = new() { AutoSize = false, Dock = DockStyle.Top, Height = 34, Font = new Font(SystemFonts.DefaultFont, FontStyle.Bold), TextAlign = ContentAlignment.MiddleLeft };
    private readonly Label _detail = new() { AutoSize = false, Dock = DockStyle.Top, Height = 34, ForeColor = Color.DimGray, TextAlign = ContentAlignment.MiddleLeft };
    private readonly Label _elapsed = new() { AutoSize = false, Dock = DockStyle.Top, Height = 30, TextAlign = ContentAlignment.MiddleLeft };
    private readonly ProgressBar _activity = new() { Dock = DockStyle.Top, Height = 10, Style = ProgressBarStyle.Marquee, MarqueeAnimationSpeed = 30 };
    private readonly System.Windows.Forms.Timer _timer = new() { Interval = 1000 };
    private readonly Stopwatch _stopwatch = Stopwatch.StartNew();
    private bool _failed;

    public StartupForm()
    {
        Text = "Fleet Miner";
        ClientSize = new Size(430, 185);
        FormBorderStyle = FormBorderStyle.FixedDialog;
        MaximizeBox = false;
        MinimizeBox = false;
        StartPosition = FormStartPosition.CenterScreen;
        var title = new Label { Text = "Fleet Miner", AutoSize = false, Dock = DockStyle.Top, Height = 40, Font = new Font(SystemFonts.DefaultFont.FontFamily, 16, FontStyle.Bold), TextAlign = ContentAlignment.MiddleLeft };
        var panel = new Panel { Dock = DockStyle.Fill, Padding = new Padding(22, 20, 22, 20) };
        panel.Controls.Add(_elapsed);
        panel.Controls.Add(_detail);
        panel.Controls.Add(_activity);
        panel.Controls.Add(_stage);
        panel.Controls.Add(title);
        Controls.Add(panel);
        SetStage("INITIALIZING");
        _timer.Tick += (_, _) => RefreshStatus();
        _timer.Start();
    }

    public string? StatusPath { get; set; }
    public bool UiOpened { get; private set; }

    public void ShowFailure(string message)
    {
        _failed = true;
        _timer.Stop();
        _activity.Style = ProgressBarStyle.Blocks;
        _activity.Value = 0;
        _stage.Text = "Không thể khởi động Fleet Miner.";
        _detail.Text = message;
        if (!Visible) Show();
    }

    protected override void OnFormClosing(FormClosingEventArgs e)
    {
        if (!_failed) { e.Cancel = true; Hide(); }
        base.OnFormClosing(e);
    }

    private void RefreshStatus()
    {
        _elapsed.Text = $"Đã chờ: {(int)_stopwatch.Elapsed.TotalSeconds} giây";
        if (_stopwatch.Elapsed.TotalSeconds >= 90 && !UiOpened)
            _detail.Text = "Fleet Miner đang khởi động lâu hơn bình thường. Ứng dụng vẫn đang tiếp tục.";
        if (string.IsNullOrWhiteSpace(StatusPath) || !File.Exists(StatusPath)) return;
        var code = File.ReadAllText(StatusPath).Trim();
        if (code.Length == 0) return;
        SetStage(code);
        if (code == "UI_OPENED") { UiOpened = true; _timer.Stop(); Hide(); }
        if (code == "FAILED") ShowFailure("Xem runtime\\logs\\startup.log để biết thêm chi tiết.");
    }

    private void SetStage(string code)
    {
        _stage.Text = code switch
        {
            "INITIALIZING" => "Đang chuẩn bị ứng dụng",
            "STARTING_BACKEND" => "Đang khởi động dịch vụ cục bộ",
            "WAITING_FOR_READY" => "Đang chờ hệ thống sẵn sàng...",
            "OPENING_UI" => "Đang mở giao diện",
            "UI_OPENED" => "Giao diện đã sẵn sàng",
            "CLEANUP" => "Đang dọn dẹp phiên làm việc",
            "FAILED" => "Khởi động không thành công",
            _ => "Đang khởi động Fleet Miner...",
        };
        if (!_failed && code != "UI_OPENED") _detail.Text = "Vui lòng chờ trong khi Fleet Miner khởi động.";
    }
}
