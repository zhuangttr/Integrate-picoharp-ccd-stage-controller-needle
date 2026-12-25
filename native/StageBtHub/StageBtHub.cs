// StageBtHub — Native x64 C# Ultra-Low-Latency Bluetooth LE GATT + WebSocket/HTTP Hub
// Zero external dependencies: compiles directly with Windows .NET 4.x csc.exe + WinRT WinMetadata.
// Provides:
//   1. Native Windows BLE GATT Peripheral Server (Service 7a4c0001-..., WriteWithoutResponse + Notify)
//   2. Native RFC 6455 WebSocket + HTTP Server (TCP_NODELAY, RAM-cached HTML/map/camera/state)
//   3. Line-delimited JSON (NDJSON) stdin/stdout IPC to Python MainWindow (auto-exits on stdin EOF)

using System;
using System.Collections.Concurrent;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Net;
using System.Net.Sockets;
using System.Security.Cryptography;
using System.Text;
using System.Threading;
using System.Threading.Tasks;
using System.Web.Script.Serialization;
using Windows.Devices.Bluetooth;
using Windows.Devices.Bluetooth.GenericAttributeProfile;
using Windows.Foundation;
using Windows.Storage.Streams;

namespace StageBtHub
{
    internal sealed class WsClient : IDisposable
    {
        public readonly int Id;
        public readonly TcpClient Tcp;
        public readonly NetworkStream Stream;
        private readonly SemaphoreSlim _writeLock = new SemaphoreSlim(1, 1);
        private int _closed;

        public WsClient(int id, TcpClient tcp, NetworkStream stream)
        {
            Id = id;
            Tcp = tcp;
            Stream = stream;
        }

        public bool IsClosed { get { return Volatile.Read(ref _closed) != 0; } }

        public async Task SendTextAsync(string text)
        {
            if (IsClosed) return;
            byte[] payload = Encoding.UTF8.GetBytes(text);
            await SendFrameAsync(0x81, payload).ConfigureAwait(false);
        }

        public async Task SendPongAsync(byte[] payload)
        {
            if (IsClosed) return;
            await SendFrameAsync(0x8A, payload ?? new byte[0]).ConfigureAwait(false);
        }

        private async Task SendFrameAsync(byte opcode, byte[] payload)
        {
            if (IsClosed) return;
            byte[] header;
            int len = payload.Length;
            if (len < 126)
            {
                header = new byte[2];
                header[0] = opcode;
                header[1] = (byte)len;
            }
            else if (len < 65536)
            {
                header = new byte[4];
                header[0] = opcode;
                header[1] = 126;
                header[2] = (byte)((len >> 8) & 0xFF);
                header[3] = (byte)(len & 0xFF);
            }
            else
            {
                header = new byte[10];
                header[0] = opcode;
                header[1] = 127;
                ulong ulen = (ulong)len;
                for (int i = 0; i < 8; i++)
                    header[2 + i] = (byte)((ulen >> (56 - 8 * i)) & 0xFF);
            }

            await _writeLock.WaitAsync().ConfigureAwait(false);
            try
            {
                if (IsClosed) return;
                await Stream.WriteAsync(header, 0, header.Length).ConfigureAwait(false);
                if (len > 0)
                    await Stream.WriteAsync(payload, 0, len).ConfigureAwait(false);
                await Stream.FlushAsync().ConfigureAwait(false);
            }
            catch
            {
                Dispose();
            }
            finally
            {
                _writeLock.Release();
            }
        }

        public void Dispose()
        {
            if (Interlocked.Exchange(ref _closed, 1) != 0) return;
            try { Stream.Close(); } catch { }
            try { Tcp.Close(); } catch { }
        }
    }

    internal static class Program
    {
        private static readonly Guid ServiceUuid = new Guid("7a4c0001-9f3e-4b2a-a8d1-5e6c3f01a401");
        private static readonly Guid CmdCharUuid = new Guid("7a4c0002-9f3e-4b2a-a8d1-5e6c3f01a401");
        private static readonly Guid TelemetryCharUuid = new Guid("7a4c0003-9f3e-4b2a-a8d1-5e6c3f01a401");
        private static readonly Guid PointsCharUuid = new Guid("7a4c0004-9f3e-4b2a-a8d1-5e6c3f01a401");

        private static readonly object StdoutLock = new object();
        private static readonly object CacheLock = new object();
        private static readonly ConcurrentDictionary<int, WsClient> WsClients = new ConcurrentDictionary<int, WsClient>();
        private static readonly CancellationTokenSource Cts = new CancellationTokenSource();

        private static int _nextClientId = 0;
        private static int _port = 8765;
        private static string _token = "";
        private static string _htmlPath = "";
        private static bool _bleEnabled = true;

        private static byte[] _htmlBytes = Encoding.UTF8.GetBytes("<html><body>StageBtHub ready</body></html>");
        private static string _stateJson = "{\"type\":\"state\",\"data\":{\"stage\":{\"x_um\":0,\"y_um\":0,\"connected\":false}}}";
        private static string _pointsJson = "{\"points\":[]}";
        private static byte[] _telemetryBinary = new byte[20];
        private static byte[] _mapPngBytes = new byte[0];
        private static byte[] _camJpgBytes = new byte[0];
        private static ushort _telemetrySeq = 0;

        // BLE GATT Server state
        private static readonly object BleLock = new object();
        private static GattServiceProvider _gattProvider;
        private static GattLocalCharacteristic _cmdChar;
        private static GattLocalCharacteristic _telemetryChar;
        private static GattLocalCharacteristic _pointsChar;
        private static volatile string _bleState = "disabled";
        private static volatile string _bleDetail = "";
        private static volatile int _bleClientCount = 0;

        private static int Main(string[] args)
        {
            Console.InputEncoding = Encoding.UTF8;
            Console.OutputEncoding = Encoding.UTF8;
            ParseArgs(args);
            LoadHtmlIntoMemory();

            TcpListener listener = null;
            try
            {
                listener = new TcpListener(IPAddress.Any, _port);
                listener.Server.SetSocketOption(SocketOptionLevel.Socket, SocketOptionName.ReuseAddress, true);
                listener.Start(64);
                _port = ((IPEndPoint)listener.LocalEndpoint).Port;
            }
            catch (Exception ex)
            {
                EmitJson(new Dictionary<string, object>
                {
                    { "type", "fatal" },
                    { "error", "TCP listen failed on port " + _port + ": " + ex.Message }
                });
                return 2;
            }

            if (_bleEnabled)
            {
                TryInitBleGatt();
            }
            else
            {
                _bleState = "disabled";
                _bleDetail = "BLE disabled by configuration";
            }

            // Warm up JIT serializer before signaling ready so first IPC/WS packet has <1 ms latency
            try
            {
                var warm = new JavaScriptSerializer();
                warm.DeserializeObject("{\"type\":\"state\",\"data\":{\"stage\":{\"x_um\":0,\"y_um\":0},\"points\":[]}}");
            }
            catch { }

            EmitJson(new Dictionary<string, object>
            {
                { "type", "ready" },
                { "port", _port },
                { "ble_state", _bleState },
                { "ble_detail", _bleDetail }
            });

            Task acceptTask = Task.Run(() => AcceptLoopAsync(listener, Cts.Token));
            Task bleWatchTask = _bleEnabled ? Task.Run(() => BleRetryLoopAsync(Cts.Token)) : Task.CompletedTask;

            // Block main thread reading stdin NDJSON commands from Python; exit cleanly on EOF
            StdinLoop();

            Cts.Cancel();
            try { listener.Stop(); } catch { }
            foreach (var kv in WsClients)
            {
                kv.Value.Dispose();
            }
            WsClients.Clear();
            StopBleGatt();
            try { Task.WaitAll(new[] { acceptTask, bleWatchTask }, 1200); } catch { }
            return 0;
        }

        private static void ParseArgs(string[] args)
        {
            for (int i = 0; i < args.Length; i++)
            {
                string a = args[i];
                if (a == "--port" && i + 1 < args.Length)
                {
                    int.TryParse(args[++i], NumberStyles.Integer, CultureInfo.InvariantCulture, out _port);
                }
                else if (a == "--token" && i + 1 < args.Length)
                {
                    _token = args[++i] ?? "";
                }
                else if (a == "--html" && i + 1 < args.Length)
                {
                    _htmlPath = args[++i] ?? "";
                }
                else if (a == "--no-ble")
                {
                    _bleEnabled = false;
                }
            }
        }

        private static void LoadHtmlIntoMemory()
        {
            if (!string.IsNullOrEmpty(_htmlPath) && File.Exists(_htmlPath))
            {
                try
                {
                    _htmlBytes = File.ReadAllBytes(_htmlPath);
                }
                catch { }
            }
        }

        private static void EmitJson(object obj)
        {
            var ser = new JavaScriptSerializer { MaxJsonLength = 16 * 1024 * 1024 };
            string line = ser.Serialize(obj);
            lock (StdoutLock)
            {
                Console.WriteLine(line);
                Console.Out.Flush();
            }
        }

        private static void EmitHubStatus()
        {
            EmitJson(new Dictionary<string, object>
            {
                { "type", "hub_status" },
                { "ws_clients", WsClients.Count },
                { "ble_clients", _bleClientCount },
                { "ble_state", _bleState },
                { "ble_detail", _bleDetail }
            });
        }

        private static void EmitCommand(string source, Dictionary<string, object> payload)
        {
            EmitJson(new Dictionary<string, object>
            {
                { "type", "cmd" },
                { "source", source },
                { "payload", payload }
            });
        }

        // -------------------------------------------------------------------
        // Stdin NDJSON IPC from Python MainWindow
        // -------------------------------------------------------------------
        private static void StdinLoop()
        {
            var ser = new JavaScriptSerializer { MaxJsonLength = 32 * 1024 * 1024 };
            string line;
            while ((line = Console.ReadLine()) != null)
            {
                line = line.Trim();
                if (line.Length == 0) continue;
                try
                {
                    var msg = ser.DeserializeObject(line) as Dictionary<string, object>;
                    if (msg == null) continue;
                    string type = msg.ContainsKey("type") ? Convert.ToString(msg["type"]) : "";
                    if (type == "shutdown")
                    {
                        break;
                    }
                    else if (type == "state")
                    {
                        HandleStateUpdate(line, msg, ser);
                    }
                    else if (type == "map_png")
                    {
                        string path = msg.ContainsKey("path") ? Convert.ToString(msg["path"]) : "";
                        if (!string.IsNullOrEmpty(path) && File.Exists(path))
                        {
                            byte[] bytes = File.ReadAllBytes(path);
                            lock (CacheLock) { _mapPngBytes = bytes; }
                        }
                        else if (string.IsNullOrEmpty(path))
                        {
                            lock (CacheLock) { _mapPngBytes = new byte[0]; }
                        }
                    }
                    else if (type == "cam_jpg")
                    {
                        string path = msg.ContainsKey("path") ? Convert.ToString(msg["path"]) : "";
                        if (!string.IsNullOrEmpty(path) && File.Exists(path))
                        {
                            byte[] bytes = File.ReadAllBytes(path);
                            lock (CacheLock) { _camJpgBytes = bytes; }
                        }
                    }
                    else if (type == "reload_html")
                    {
                        LoadHtmlIntoMemory();
                    }
                }
                catch { }
            }
        }

        private static double GetDouble(Dictionary<string, object> d, string key, double defVal)
        {
            object v;
            if (d == null || !d.TryGetValue(key, out v) || v == null) return defVal;
            try { return Convert.ToDouble(v, CultureInfo.InvariantCulture); }
            catch { return defVal; }
        }

        private static bool GetBool(Dictionary<string, object> d, string key, bool defVal)
        {
            object v;
            if (d == null || !d.TryGetValue(key, out v) || v == null) return defVal;
            try { return Convert.ToBoolean(v, CultureInfo.InvariantCulture); }
            catch { return defVal; }
        }

        private static void HandleStateUpdate(string rawLine, Dictionary<string, object> msg, JavaScriptSerializer ser)
        {
            var data = msg.ContainsKey("data") ? msg["data"] as Dictionary<string, object> : null;
            byte[] binTelem = BuildTelemetryPacket(data);
            string ptsJson = null;

            if (data != null && data.ContainsKey("points"))
            {
                var ptsPayload = new Dictionary<string, object>
                {
                    { "points", data["points"] },
                    { "status", data.ContainsKey("status_text") ? data["status_text"] : "" }
                };
                ptsJson = ser.Serialize(ptsPayload);
            }

            bool ptsChanged = false;
            lock (CacheLock)
            {
                _stateJson = rawLine;
                _telemetryBinary = binTelem;
                if (ptsJson != null && ptsJson != _pointsJson)
                {
                    _pointsJson = ptsJson;
                    ptsChanged = true;
                }
            }

            // Broadcast immediately to all WebSocket clients (non-blocking)
            foreach (var kv in WsClients)
            {
                WsClient c = kv.Value;
                if (!c.IsClosed)
                {
                    var _ = c.SendTextAsync(rawLine);
                }
            }

            // Push ultra-low-latency BLE binary notification immediately
            NotifyBleTelemetry(binTelem);
            if (ptsChanged && ptsJson != null)
            {
                NotifyBlePoints(ptsJson);
            }
        }

        private static byte[] BuildTelemetryPacket(Dictionary<string, object> data)
        {
            byte[] buf = new byte[20];
            float x = 0f, y = 0f, cps = 0f;
            byte flags = 0;
            ushort ptCount = 0, spCount = 0;

            if (data != null)
            {
                var st = data.ContainsKey("stage") ? data["stage"] as Dictionary<string, object> : null;
                if (st != null)
                {
                    x = (float)GetDouble(st, "x_um", 0.0);
                    y = (float)GetDouble(st, "y_um", 0.0);
                    if (GetBool(st, "connected", false)) flags |= 0x04;
                }
                var cnt = data.ContainsKey("counter") ? data["counter"] as Dictionary<string, object> : null;
                if (cnt != null)
                {
                    cps = (float)GetDouble(cnt, "net_cps", 0.0);
                }
                if (GetBool(data, "busy", false)) flags |= 0x01;
                if (GetBool(data, "estop_latched", false)) flags |= 0x02;
                if (GetBool(data, "needle_retracted", true)) flags |= 0x08;

                var pts = data.ContainsKey("points") ? data["points"] as object[] : null;
                if (pts != null) ptCount = (ushort)Math.Min(65535, pts.Length);
                var sps = data.ContainsKey("spots") ? data["spots"] as object[] : null;
                if (sps != null) spCount = (ushort)Math.Min(65535, sps.Length);
            }

            ushort seq = unchecked(++_telemetrySeq);
            System.Buffer.BlockCopy(BitConverter.GetBytes(x), 0, buf, 0, 4);
            System.Buffer.BlockCopy(BitConverter.GetBytes(y), 0, buf, 4, 4);
            System.Buffer.BlockCopy(BitConverter.GetBytes(cps), 0, buf, 8, 4);
            buf[12] = flags;
            buf[13] = 0;
            System.Buffer.BlockCopy(BitConverter.GetBytes(ptCount), 0, buf, 14, 2);
            System.Buffer.BlockCopy(BitConverter.GetBytes(spCount), 0, buf, 16, 2);
            System.Buffer.BlockCopy(BitConverter.GetBytes(seq), 0, buf, 18, 2);
            return buf;
        }

        // -------------------------------------------------------------------
        // Native Windows WinRT BLE GATT Peripheral Server
        // -------------------------------------------------------------------
        private static T AwaitWinRt<T>(IAsyncOperation<T> op)
        {
            using (var ev = new ManualResetEventSlim(false))
            {
                op.Completed = (info, status) => ev.Set();
                ev.Wait();
                return op.GetResults();
            }
        }

        private static IBuffer BytesToIBuffer(byte[] bytes)
        {
            using (var writer = new DataWriter())
            {
                if (bytes != null && bytes.Length > 0)
                    writer.WriteBytes(bytes);
                return writer.DetachBuffer();
            }
        }

        private static byte[] IBufferToBytes(IBuffer buffer)
        {
            if (buffer == null || buffer.Length == 0) return new byte[0];
            byte[] data = new byte[buffer.Length];
            using (var reader = DataReader.FromBuffer(buffer))
            {
                reader.ReadBytes(data);
            }
            return data;
        }

        private static void TryInitBleGatt()
        {
            lock (BleLock)
            {
                if (_gattProvider != null) return;
                try
                {
                    var adapter = AwaitWinRt(BluetoothAdapter.GetDefaultAsync());
                    if (adapter == null)
                    {
                        _bleState = "no_adapter";
                        _bleDetail = "Bluetooth アダプタが見つかりません";
                        return;
                    }
                    if (!adapter.IsPeripheralRoleSupported)
                    {
                        _bleState = "unsupported";
                        _bleDetail = "この Bluetooth アダプタは BLE ペリフェラル (GATT サーバー) 非対応です";
                        return;
                    }

                    var res = AwaitWinRt(GattServiceProvider.CreateAsync(ServiceUuid));
                    if (res.Error != BluetoothError.Success)
                    {
                        _bleState = res.Error == BluetoothError.RadioNotAvailable ? "radio_off" : "error";
                        _bleDetail = res.Error == BluetoothError.RadioNotAvailable
                            ? "Windows の Bluetooth が OFF です（ON にすると自動有効化されます）"
                            : ("BLE GATT 初期化エラー: " + res.Error);
                        return;
                    }

                    var provider = res.ServiceProvider;
                    var service = provider.Service;

                    // 1. Command characteristic (Write + WriteWithoutResponse for <10 ms jog / E-STOP)
                    var cmdParams = new GattLocalCharacteristicParameters
                    {
                        CharacteristicProperties = GattCharacteristicProperties.Write | GattCharacteristicProperties.WriteWithoutResponse,
                        WriteProtectionLevel = GattProtectionLevel.Plain,
                        UserDescription = "Stage Command"
                    };
                    var cmdRes = AwaitWinRt(service.CreateCharacteristicAsync(CmdCharUuid, cmdParams));
                    if (cmdRes.Error != BluetoothError.Success)
                        throw new InvalidOperationException("Create CmdChar failed: " + cmdRes.Error);
                    _cmdChar = cmdRes.Characteristic;
                    _cmdChar.WriteRequested += OnBleWriteRequested;

                    // 2. Telemetry characteristic (Read + Notify — 20-byte binary frame)
                    var telParams = new GattLocalCharacteristicParameters
                    {
                        CharacteristicProperties = GattCharacteristicProperties.Read | GattCharacteristicProperties.Notify,
                        ReadProtectionLevel = GattProtectionLevel.Plain,
                        UserDescription = "Stage Telemetry"
                    };
                    var telRes = AwaitWinRt(service.CreateCharacteristicAsync(TelemetryCharUuid, telParams));
                    if (telRes.Error != BluetoothError.Success)
                        throw new InvalidOperationException("Create TelemetryChar failed: " + telRes.Error);
                    _telemetryChar = telRes.Characteristic;
                    _telemetryChar.ReadRequested += OnBleTelemetryRead;
                    _telemetryChar.SubscribedClientsChanged += OnBleSubscribersChanged;

                    // 3. Points/status JSON characteristic (Read + Notify)
                    var ptsParams = new GattLocalCharacteristicParameters
                    {
                        CharacteristicProperties = GattCharacteristicProperties.Read | GattCharacteristicProperties.Notify,
                        ReadProtectionLevel = GattProtectionLevel.Plain,
                        UserDescription = "Registered Points"
                    };
                    var ptsRes = AwaitWinRt(service.CreateCharacteristicAsync(PointsCharUuid, ptsParams));
                    if (ptsRes.Error != BluetoothError.Success)
                        throw new InvalidOperationException("Create PointsChar failed: " + ptsRes.Error);
                    _pointsChar = ptsRes.Characteristic;
                    _pointsChar.ReadRequested += OnBlePointsRead;

                    var advParams = new GattServiceProviderAdvertisingParameters
                    {
                        IsDiscoverable = true,
                        IsConnectable = true
                    };
                    provider.StartAdvertising(advParams);
                    _gattProvider = provider;
                    _bleState = "advertising";
                    _bleDetail = "BLE GATT 広告中 (Service 7a4c0001)";
                }
                catch (Exception ex)
                {
                    StopBleGattLocked();
                    _bleState = "error";
                    _bleDetail = "BLE 起動エラー: " + ex.Message;
                }
            }
        }

        private static async Task BleRetryLoopAsync(CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                try
                {
                    await Task.Delay(5000, ct).ConfigureAwait(false);
                }
                catch { break; }

                if (_bleState == "radio_off" || _bleState == "error")
                {
                    string prev = _bleState;
                    TryInitBleGatt();
                    if (_bleState != prev)
                    {
                        EmitHubStatus();
                    }
                }
            }
        }

        private static void StopBleGatt()
        {
            lock (BleLock)
            {
                StopBleGattLocked();
            }
        }

        private static void StopBleGattLocked()
        {
            try
            {
                if (_gattProvider != null)
                {
                    _gattProvider.StopAdvertising();
                }
            }
            catch { }
            _gattProvider = null;
            _cmdChar = null;
            _telemetryChar = null;
            _pointsChar = null;
            _bleClientCount = 0;
        }

        private static void OnBleSubscribersChanged(GattLocalCharacteristic sender, object args)
        {
            try
            {
                _bleClientCount = sender.SubscribedClients.Count;
                EmitHubStatus();
                if (_bleClientCount > 0)
                {
                    byte[] bin;
                    lock (CacheLock) { bin = _telemetryBinary; }
                    NotifyBleTelemetry(bin);
                }
            }
            catch { }
        }

        private static void OnBleTelemetryRead(GattLocalCharacteristic sender, GattReadRequestedEventArgs args)
        {
            var deferral = args.GetDeferral();
            try
            {
                var req = AwaitWinRt(args.GetRequestAsync());
                if (req != null)
                {
                    byte[] bin;
                    lock (CacheLock) { bin = _telemetryBinary; }
                    req.RespondWithValue(BytesToIBuffer(bin));
                }
            }
            catch { }
            finally { deferral.Complete(); }
        }

        private static void OnBlePointsRead(GattLocalCharacteristic sender, GattReadRequestedEventArgs args)
        {
            var deferral = args.GetDeferral();
            try
            {
                var req = AwaitWinRt(args.GetRequestAsync());
                if (req != null)
                {
                    string pj;
                    lock (CacheLock) { pj = _pointsJson; }
                    byte[] raw = Encoding.UTF8.GetBytes(pj);
                    if (raw.Length > 500)
                    {
                        // Clamp safely to BLE characteristic read limit
                        byte[] trimmed = new byte[500];
                        System.Buffer.BlockCopy(raw, 0, trimmed, 0, 500);
                        raw = trimmed;
                    }
                    req.RespondWithValue(BytesToIBuffer(raw));
                }
            }
            catch { }
            finally { deferral.Complete(); }
        }

        private static void OnBleWriteRequested(GattLocalCharacteristic sender, GattWriteRequestedEventArgs args)
        {
            var deferral = args.GetDeferral();
            try
            {
                var req = AwaitWinRt(args.GetRequestAsync());
                if (req == null) return;
                byte[] data = IBufferToBytes(req.Value);
                if (req.Option == GattWriteOption.WriteWithResponse)
                {
                    req.Respond();
                }
                DispatchBleCommandBytes(data);
            }
            catch { }
            finally { deferral.Complete(); }
        }

        private static void DispatchBleCommandBytes(byte[] data)
        {
            if (data == null || data.Length == 0) return;

            // UTF-8 JSON command starting with '{' (0x7B)
            if (data[0] == 0x7B)
            {
                try
                {
                    string txt = Encoding.UTF8.GetString(data);
                    var ser = new JavaScriptSerializer();
                    var dict = ser.DeserializeObject(txt) as Dictionary<string, object>;
                    if (dict != null) EmitCommand("ble", dict);
                }
                catch { }
                return;
            }

            // Ultra-fast binary protocol (zero JSON parse latency!)
            byte opcode = data[0];
            if (opcode == 0x01 && data.Length >= 9)
            {
                float dx = BitConverter.ToSingle(data, 1);
                float dy = BitConverter.ToSingle(data, 5);
                EmitCommand("ble", new Dictionary<string, object>
                {
                    { "op", "jog" }, { "dx_um", (double)dx }, { "dy_um", (double)dy }
                });
            }
            else if (opcode == 0x02 && data.Length >= 9)
            {
                float x = BitConverter.ToSingle(data, 1);
                float y = BitConverter.ToSingle(data, 5);
                EmitCommand("ble", new Dictionary<string, object>
                {
                    { "op", "move_abs" }, { "x_um", (double)x }, { "y_um", (double)y }
                });
            }
            else if (opcode == 0x03)
            {
                EmitCommand("ble", new Dictionary<string, object> { { "op", "estop" } });
            }
            else if (opcode == 0x04)
            {
                EmitCommand("ble", new Dictionary<string, object> { { "op", "estop_reset" } });
            }
            else if (opcode == 0x05)
            {
                EmitCommand("ble", new Dictionary<string, object> { { "op", "refresh" } });
            }
            else if (opcode == 0x06)
            {
                EmitCommand("ble", new Dictionary<string, object>
                {
                    { "op", "add_point" }, { "use_current", true }
                });
            }
        }

        private static void NotifyBleTelemetry(byte[] bin)
        {
            var ch = _telemetryChar;
            if (ch == null || _bleClientCount <= 0) return;
            try
            {
                var _ = ch.NotifyValueAsync(BytesToIBuffer(bin));
            }
            catch { }
        }

        private static void NotifyBlePoints(string ptsJson)
        {
            var ch = _pointsChar;
            if (ch == null || _bleClientCount <= 0) return;
            try
            {
                byte[] raw = Encoding.UTF8.GetBytes(ptsJson);
                if (raw.Length <= 500)
                {
                    var _ = ch.NotifyValueAsync(BytesToIBuffer(raw));
                }
            }
            catch { }
        }

        // -------------------------------------------------------------------
        // Native RFC 6455 WebSocket + HTTP Server (TCP_NODELAY)
        // -------------------------------------------------------------------
        private static async Task AcceptLoopAsync(TcpListener listener, CancellationToken ct)
        {
            while (!ct.IsCancellationRequested)
            {
                TcpClient tcp = null;
                try
                {
                    tcp = await listener.AcceptTcpClientAsync().ConfigureAwait(false);
                    tcp.NoDelay = true;
                    var _ = Task.Run(() => HandleTcpClientAsync(tcp, ct));
                }
                catch
                {
                    if (tcp != null) try { tcp.Close(); } catch { }
                    if (ct.IsCancellationRequested) break;
                }
            }
        }

        private static async Task HandleTcpClientAsync(TcpClient tcp, CancellationToken ct)
        {
            NetworkStream stream = null;
            bool handedToWs = false;
            try
            {
                stream = tcp.GetStream();
                stream.ReadTimeout = 10000;
                var req = await ReadHttpRequestAsync(stream, ct).ConfigureAwait(false);
                if (req == null) return;

                string reqToken = ExtractToken(req.Query, req.Headers);
                bool authed = string.IsNullOrEmpty(_token) || string.Equals(reqToken, _token, StringComparison.Ordinal);

                // WebSocket Upgrade on /ws
                string upgrade;
                if (req.Path == "/ws" && req.Headers.TryGetValue("upgrade", out upgrade) &&
                    upgrade.Equals("websocket", StringComparison.OrdinalIgnoreCase))
                {
                    if (!authed)
                    {
                        await WriteHttpResponseAsync(stream, 403, "Forbidden", "text/plain; charset=utf-8", Encoding.UTF8.GetBytes("Invalid token")).ConfigureAwait(false);
                        return;
                    }
                    string wsKey;
                    if (!req.Headers.TryGetValue("sec-websocket-key", out wsKey) || string.IsNullOrWhiteSpace(wsKey))
                    {
                        await WriteHttpResponseAsync(stream, 400, "Bad Request", "text/plain", Encoding.UTF8.GetBytes("Missing key")).ConfigureAwait(false);
                        return;
                    }
                    string accept = ComputeWsAccept(wsKey.Trim());
                    string hs =
                        "HTTP/1.1 101 Switching Protocols\r\n" +
                        "Upgrade: websocket\r\n" +
                        "Connection: Upgrade\r\n" +
                        "Sec-WebSocket-Accept: " + accept + "\r\n\r\n";
                    byte[] hsBytes = Encoding.ASCII.GetBytes(hs);
                    await stream.WriteAsync(hsBytes, 0, hsBytes.Length, ct).ConfigureAwait(false);
                    await stream.FlushAsync(ct).ConfigureAwait(false);

                    stream.ReadTimeout = Timeout.Infinite;
                    int cid = Interlocked.Increment(ref _nextClientId);
                    var client = new WsClient(cid, tcp, stream);
                    WsClients[cid] = client;
                    handedToWs = true;
                    EmitHubStatus();
                    await RunWsSessionAsync(client, ct).ConfigureAwait(false);
                    return;
                }

                // Regular HTTP endpoints
                if (req.Method == "GET" && (req.Path == "/" || req.Path == "/index.html"))
                {
                    byte[] body;
                    lock (CacheLock) { body = _htmlBytes; }
                    await WriteHttpResponseAsync(stream, 200, "OK", "text/html; charset=utf-8", body).ConfigureAwait(false);
                    return;
                }

                if (req.Method == "GET" && req.Path == "/api/health")
                {
                    string body = "{\"ok\":true,\"ble_state\":\"" + _bleState + "\",\"ws_clients\":" + WsClients.Count + "}";
                    await WriteHttpResponseAsync(stream, 200, "OK", "application/json; charset=utf-8", Encoding.UTF8.GetBytes(body)).ConfigureAwait(false);
                    return;
                }

                if (!authed)
                {
                    await WriteHttpResponseAsync(stream, 401, "Unauthorized", "application/json; charset=utf-8",
                        Encoding.UTF8.GetBytes("{\"error\":\"アクセストークンが必要です（PC の QR コードから開いてください）\"}")).ConfigureAwait(false);
                    return;
                }

                if (req.Method == "GET" && req.Path == "/api/state")
                {
                    string st;
                    lock (CacheLock) { st = _stateJson; }
                    await WriteHttpResponseAsync(stream, 200, "OK", "application/json; charset=utf-8", Encoding.UTF8.GetBytes(st)).ConfigureAwait(false);
                    return;
                }

                if (req.Method == "GET" && req.Path == "/api/map.png")
                {
                    byte[] png;
                    lock (CacheLock) { png = _mapPngBytes; }
                    if (png == null || png.Length == 0)
                    {
                        await WriteHttpResponseAsync(stream, 404, "Not Found", "text/plain", Encoding.UTF8.GetBytes("No map")).ConfigureAwait(false);
                    }
                    else
                    {
                        await WriteHttpResponseAsync(stream, 200, "OK", "image/png", png).ConfigureAwait(false);
                    }
                    return;
                }

                if (req.Method == "GET" && req.Path == "/api/camera.jpg")
                {
                    byte[] jpg;
                    lock (CacheLock) { jpg = _camJpgBytes; }
                    if (jpg == null || jpg.Length == 0)
                    {
                        await WriteHttpResponseAsync(stream, 404, "Not Found", "text/plain", Encoding.UTF8.GetBytes("No frame")).ConfigureAwait(false);
                    }
                    else
                    {
                        await WriteHttpResponseAsync(stream, 200, "OK", "image/jpeg", jpg).ConfigureAwait(false);
                    }
                    return;
                }

                if (req.Method == "POST" && req.Path == "/api/cmd")
                {
                    string parseErr = null;
                    Dictionary<string, object> dict = null;
                    try
                    {
                        string json = Encoding.UTF8.GetString(req.Body);
                        var ser = new JavaScriptSerializer();
                        dict = ser.DeserializeObject(json) as Dictionary<string, object>;
                    }
                    catch (Exception ex)
                    {
                        parseErr = ex.Message;
                    }
                    if (parseErr != null || dict == null)
                    {
                        string errMsg = parseErr != null ? parseErr.Replace("\"", "'") : "Invalid JSON";
                        await WriteHttpResponseAsync(stream, 400, "Bad Request", "application/json",
                            Encoding.UTF8.GetBytes("{\"error\":\"" + errMsg + "\"}")).ConfigureAwait(false);
                        return;
                    }
                    EmitCommand("http", dict);
                    await WriteHttpResponseAsync(stream, 200, "OK", "application/json",
                        Encoding.UTF8.GetBytes("{\"ok\":true}")).ConfigureAwait(false);
                    return;
                }

                await WriteHttpResponseAsync(stream, 404, "Not Found", "text/plain", Encoding.UTF8.GetBytes("Not Found")).ConfigureAwait(false);
            }
            catch { }
            finally
            {
                if (!handedToWs)
                {
                    if (stream != null) try { stream.Close(); } catch { }
                    try { tcp.Close(); } catch { }
                }
            }
        }

        private static async Task RunWsSessionAsync(WsClient client, CancellationToken ct)
        {
            var ser = new JavaScriptSerializer();
            try
            {
                // Push latest state snapshot immediately upon connect
                string initial;
                lock (CacheLock) { initial = _stateJson; }
                await client.SendTextAsync(initial).ConfigureAwait(false);

                while (!ct.IsCancellationRequested && !client.IsClosed)
                {
                    var frame = await ReadWsFrameAsync(client.Stream, ct).ConfigureAwait(false);
                    if (frame == null) break;
                    byte op = (byte)(frame.Item1 & 0x0F);
                    byte[] payload = frame.Item2;

                    if (op == 0x8) break; // Close
                    if (op == 0x9) // Ping
                    {
                        await client.SendPongAsync(payload).ConfigureAwait(false);
                        continue;
                    }
                    if (op == 0x1) // Text JSON
                    {
                        string txt = Encoding.UTF8.GetString(payload);
                        try
                        {
                            var dict = ser.DeserializeObject(txt) as Dictionary<string, object>;
                            if (dict != null)
                            {
                                object opObj;
                                if (dict.TryGetValue("op", out opObj) && Convert.ToString(opObj) == "ping")
                                {
                                    var pong = new Dictionary<string, object>
                                    {
                                        { "type", "pong" },
                                        { "ts", dict.ContainsKey("ts") ? dict["ts"] : 0 }
                                    };
                                    await client.SendTextAsync(ser.Serialize(pong)).ConfigureAwait(false);
                                    continue;
                                }
                                EmitCommand("ws", dict);
                            }
                        }
                        catch { }
                    }
                    else if (op == 0x2) // Binary ultra-fast packet (same format as BLE)
                    {
                        DispatchBleCommandBytes(payload);
                    }
                }
            }
            catch { }
            finally
            {
                WsClient removed;
                WsClients.TryRemove(client.Id, out removed);
                client.Dispose();
                EmitHubStatus();
            }
        }

        private static async Task<Tuple<byte, byte[]>> ReadWsFrameAsync(NetworkStream stream, CancellationToken ct)
        {
            byte[] hdr = await ReadExactAsync(stream, 2, ct).ConfigureAwait(false);
            if (hdr == null) return null;
            byte b0 = hdr[0];
            byte b1 = hdr[1];
            bool masked = (b1 & 0x80) != 0;
            long len = b1 & 0x7F;
            if (len == 126)
            {
                byte[] ext = await ReadExactAsync(stream, 2, ct).ConfigureAwait(false);
                if (ext == null) return null;
                len = (ext[0] << 8) | ext[1];
            }
            else if (len == 127)
            {
                byte[] ext = await ReadExactAsync(stream, 8, ct).ConfigureAwait(false);
                if (ext == null) return null;
                len = 0;
                for (int i = 0; i < 8; i++) len = (len << 8) | ext[i];
            }
            if (len < 0 || len > 1024 * 1024) return null;

            byte[] maskKey = null;
            if (masked)
            {
                maskKey = await ReadExactAsync(stream, 4, ct).ConfigureAwait(false);
                if (maskKey == null) return null;
            }
            byte[] payload = len > 0 ? await ReadExactAsync(stream, (int)len, ct).ConfigureAwait(false) : new byte[0];
            if (payload == null) return null;
            if (masked && maskKey != null)
            {
                for (int i = 0; i < payload.Length; i++)
                    payload[i] ^= maskKey[i & 3];
            }
            return Tuple.Create(b0, payload);
        }

        private static async Task<byte[]> ReadExactAsync(NetworkStream stream, int count, CancellationToken ct)
        {
            byte[] buf = new byte[count];
            int offset = 0;
            while (offset < count)
            {
                int n = await stream.ReadAsync(buf, offset, count - offset, ct).ConfigureAwait(false);
                if (n <= 0) return null;
                offset += n;
            }
            return buf;
        }

        private sealed class HttpReq
        {
            public string Method;
            public string Path;
            public string Query;
            public Dictionary<string, string> Headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
            public byte[] Body = new byte[0];
        }

        private static async Task<HttpReq> ReadHttpRequestAsync(NetworkStream stream, CancellationToken ct)
        {
            var ms = new MemoryStream();
            byte[] chunk = new byte[4096];
            int headerEnd = -1;
            while (headerEnd < 0 && ms.Length < 65536)
            {
                int n = await stream.ReadAsync(chunk, 0, chunk.Length, ct).ConfigureAwait(false);
                if (n <= 0) return null;
                ms.Write(chunk, 0, n);
                byte[] arr = ms.GetBuffer();
                int len = (int)ms.Length;
                for (int i = 3; i < len; i++)
                {
                    if (arr[i - 3] == '\r' && arr[i - 2] == '\n' && arr[i - 1] == '\r' && arr[i] == '\n')
                    {
                        headerEnd = i + 1;
                        break;
                    }
                }
            }
            if (headerEnd < 0) return null;

            byte[] all = ms.ToArray();
            string headerText = Encoding.ASCII.GetString(all, 0, headerEnd - 4);
            string[] lines = headerText.Split(new[] { "\r\n" }, StringSplitOptions.None);
            if (lines.Length == 0) return null;
            string[] reqParts = lines[0].Split(' ');
            if (reqParts.Length < 2) return null;

            var req = new HttpReq { Method = reqParts[0].ToUpperInvariant() };
            string target = reqParts[1];
            int qIdx = target.IndexOf('?');
            if (qIdx >= 0)
            {
                req.Path = target.Substring(0, qIdx);
                req.Query = target.Substring(qIdx + 1);
            }
            else
            {
                req.Path = target;
                req.Query = "";
            }

            for (int i = 1; i < lines.Length; i++)
            {
                int c = lines[i].IndexOf(':');
                if (c > 0)
                {
                    string k = lines[i].Substring(0, c).Trim();
                    string v = lines[i].Substring(c + 1).Trim();
                    req.Headers[k] = v;
                }
            }

            int contentLen = 0;
            string clStr;
            if (req.Headers.TryGetValue("content-length", out clStr))
            {
                int.TryParse(clStr, out contentLen);
            }
            if (contentLen > 0 && contentLen <= 2 * 1024 * 1024)
            {
                byte[] body = new byte[contentLen];
                int already = Math.Min(contentLen, all.Length - headerEnd);
                if (already > 0) System.Buffer.BlockCopy(all, headerEnd, body, 0, already);
                int off = already;
                while (off < contentLen)
                {
                    int n = await stream.ReadAsync(body, off, contentLen - off, ct).ConfigureAwait(false);
                    if (n <= 0) break;
                    off += n;
                }
                req.Body = body;
            }
            return req;
        }

        private static string ExtractToken(string query, Dictionary<string, string> headers)
        {
            string h;
            if (headers.TryGetValue("x-auth-token", out h) && !string.IsNullOrWhiteSpace(h))
                return h.Trim();
            if (!string.IsNullOrEmpty(query))
            {
                foreach (string pair in query.Split('&'))
                {
                    int eq = pair.IndexOf('=');
                    if (eq <= 0) continue;
                    string k = pair.Substring(0, eq);
                    if (k == "t" || k == "token")
                        return Uri.UnescapeDataString(pair.Substring(eq + 1));
                }
            }
            return "";
        }

        private static string ComputeWsAccept(string key)
        {
            const string magic = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
            using (var sha1 = SHA1.Create())
            {
                byte[] hash = sha1.ComputeHash(Encoding.ASCII.GetBytes(key + magic));
                return Convert.ToBase64String(hash);
            }
        }

        private static async Task WriteHttpResponseAsync(NetworkStream stream, int code, string reason, string contentType, byte[] body)
        {
            body = body ?? new byte[0];
            string hdr =
                "HTTP/1.1 " + code + " " + reason + "\r\n" +
                "Content-Type: " + contentType + "\r\n" +
                "Content-Length: " + body.Length + "\r\n" +
                "Cache-Control: no-store\r\n" +
                "Connection: close\r\n\r\n";
            byte[] hb = Encoding.ASCII.GetBytes(hdr);
            await stream.WriteAsync(hb, 0, hb.Length).ConfigureAwait(false);
            if (body.Length > 0)
                await stream.WriteAsync(body, 0, body.Length).ConfigureAwait(false);
            await stream.FlushAsync().ConfigureAwait(false);
        }
    }
}
