import AVFoundation
import CoreImage
import CoreMotion
import ImageIO
import Network
import SwiftUI
import UIKit
import simd

@main
struct StereoBridgeApp: App {
    var body: some Scene {
        WindowGroup { BridgeView() }
    }
}

private struct BridgeView: View {
    @Environment(\.scenePhase) private var scenePhase
    @StateObject private var bridge = StereoBridge()
    // Saved on the phone so the address and token survive relaunches and can
    // change without rebuilding. Build settings only seed the first launch.
    @AppStorage("serverURL") private var serverURL = BridgeView.defaultServerURL
    @AppStorage("serverToken") private var serverToken = BridgeView.buildSetting("StereoServerToken")

    private var keepAwake: Bool { scenePhase == .active && bridge.isActive }
    private var isConfigured: Bool {
        !serverURL.trimmingCharacters(in: .whitespaces).isEmpty
            && !serverToken.trimmingCharacters(in: .whitespaces).isEmpty
    }

    var body: some View {
        Form {
            Section("Server") {
                TextField("http://your-mac.local:8765", text: $serverURL)
                    .keyboardType(.URL)
                    .textContentType(.URL)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .disabled(bridge.isActive)
                SecureField("Token", text: $serverToken)
                    .textInputAutocapitalization(.never)
                    .autocorrectionDisabled()
                    .disabled(bridge.isActive)
            }
            Section("Camera") {
                LabeledContent(bridge.model, value: bridge.hardwareIdentifier)
                Text(bridge.status).foregroundStyle(.secondary)
                Button(bridge.isActive ? "Stop streaming" : "Start streaming") {
                    if bridge.isActive { bridge.stop() } else { start() }
                }
                .disabled(!bridge.isActive && !isConfigured)
                Text("Focus is set once when streaming starts, then held. Hold your hand where you will work and press Refocus on the computer if the picture is soft.")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
        .onAppear { if !bridge.isActive && isConfigured { start() } }
        .onChange(of: scenePhase) { _, phase in
            if phase == .background { bridge.stop() }
            else if phase == .active && !bridge.isActive && isConfigured { start() }
        }
        .onChange(of: keepAwake, initial: true) { _, keepAwake in
            UIApplication.shared.isIdleTimerDisabled = keepAwake
        }
        .onDisappear { UIApplication.shared.isIdleTimerDisabled = false }
    }

    private func start() {
        var address = serverURL.trimmingCharacters(in: .whitespacesAndNewlines)
        // Accept a bare host name: assume HTTP on the stereo server's port.
        if !address.contains("://") { address = "http://\(address)" }
        if let parts = URLComponents(string: address), parts.port == nil, parts.host != nil,
           parts.path.isEmpty || parts.path == "/" {
            address = "\(parts.scheme ?? "http")://\(parts.host!):8765"
        }
        bridge.start(serverURL: address, token: serverToken)
    }

    /// Optional STEREO_SERVER_HOST / STEREO_SERVER_TOKEN build settings, empty when unset.
    private static func buildSetting(_ key: String) -> String {
        let value = (Bundle.main.infoDictionary?[key] as? String ?? "").trimmingCharacters(in: .whitespaces)
        return value.hasPrefix("$(") ? "" : value
    }

    private static var defaultServerURL: String {
        let host = buildSetting("StereoServerHost")
        return host.isEmpty ? "" : "http://\(host):8765"
    }
}

private struct CameraIntrinsics: Encodable {
    let width: Int
    let height: Int
    let fx: Float
    let fy: Float
    let cx: Float
    let cy: Float
    let camera: String
}

private struct FrameMetadata: Encodable {
    let model: String
    let hardwareIdentifier: String
    let left: CameraIntrinsics
    let right: CameraIntrinsics
    let translationMeters: [Float]
    let rightRotation: [Float]
    let timestampMs: Double
    let captureToCallbackMs: Double?
    let captureToUploadMs: Double?
    let source = "live"
    let calibrationSource = "Factory camera intrinsics and baseline"
}

private struct StereoCapture {
    let device: AVCaptureDevice
    let session: AVCaptureMultiCamSession
    let synchronizer: AVCaptureDataOutputSynchronizer
    let leftOutput: AVCaptureVideoDataOutput
    let rightOutput: AVCaptureVideoDataOutput
    let rightName: String
    let translation: SIMD3<Float>
    let rightRotation: [Float]
}

/// The front depth camera: one colour stream and a distance for every pixel of it.
private struct DepthCapture {
    let session: AVCaptureSession
    let synchronizer: AVCaptureDataOutputSynchronizer
    let videoOutput: AVCaptureVideoDataOutput
    let depthOutput: AVCaptureDepthDataOutput
}

private struct DepthMetadata: Encodable {
    let mode = "depth"
    let model: String
    let hardwareIdentifier: String
    let color: CameraIntrinsics
    let depthWidth: Int
    let depthHeight: Int
    /// The depth picture's own calibration, for checking it against the colour picture's:
    /// fx, fy, cx, cy and the picture size they refer to.
    let depthCalibration: [Float]?
    /// Direction of gravity in the phone's own axes (x right, y to the top edge, z out of the screen).
    let gravity: [Double]?
    let timestampMs: Double
    let captureToUploadMs: Double?
}

private struct CaptureError: LocalizedError {
    let message: String
    var errorDescription: String? { message }
}

private final class StereoBridge: NSObject, ObservableObject, AVCaptureDataOutputSynchronizerDelegate, @unchecked Sendable {
    @Published private(set) var isActive = false
    @Published private(set) var status = "Enter the server URL to start."

    let hardwareIdentifier: String = {
        // The simulator reports the Mac's architecture; it exposes the
        // simulated device's identifier through the environment instead.
        if let simulated = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"] {
            return simulated
        }
        var info = utsname()
        uname(&info)
        return withUnsafeBytes(of: info.machine) { bytes in
            String(decoding: bytes.prefix { $0 != 0 }, as: UTF8.self)
        }
    }()

    // Display name only. Calibration never depends on this table: intrinsics
    // come from each frame and the baseline from the factory extrinsics, so
    // unlisted phones still work and show their hardware identifier.
    var model: String { Self.marketingNames[hardwareIdentifier] ?? hardwareIdentifier }

    private static let marketingNames: [String: String] = [
        "iPhone12,1": "iPhone 11", "iPhone12,3": "iPhone 11 Pro", "iPhone12,5": "iPhone 11 Pro Max",
        "iPhone13,1": "iPhone 12 mini", "iPhone13,2": "iPhone 12",
        "iPhone13,3": "iPhone 12 Pro", "iPhone13,4": "iPhone 12 Pro Max",
        "iPhone14,4": "iPhone 13 mini", "iPhone14,5": "iPhone 13",
        "iPhone14,2": "iPhone 13 Pro", "iPhone14,3": "iPhone 13 Pro Max",
        "iPhone14,7": "iPhone 14", "iPhone14,8": "iPhone 14 Plus",
        "iPhone15,2": "iPhone 14 Pro", "iPhone15,3": "iPhone 14 Pro Max",
        "iPhone15,4": "iPhone 15", "iPhone15,5": "iPhone 15 Plus",
        "iPhone16,1": "iPhone 15 Pro", "iPhone16,2": "iPhone 15 Pro Max",
        "iPhone17,3": "iPhone 16", "iPhone17,4": "iPhone 16 Plus",
        "iPhone17,1": "iPhone 16 Pro", "iPhone17,2": "iPhone 16 Pro Max",
        "iPhone18,3": "iPhone 17", "iPhone18,4": "iPhone Air",
        "iPhone18,1": "iPhone 17 Pro", "iPhone18,2": "iPhone 17 Pro Max",
    ]

    private let queue = DispatchQueue(label: "stereo.capture", qos: .userInitiated)
    private let imageContext = CIContext(options: [.cacheIntermediates: false])
    private let colorSpace = CGColorSpace(name: CGColorSpace.sRGB)!
    private let network: URLSession = {
        let configuration = URLSessionConfiguration.ephemeral
        configuration.timeoutIntervalForRequest = 4
        configuration.timeoutIntervalForResource = 4
        return URLSession(configuration: configuration)
    }()

    // The capture queue owns the session and all upload state.
    private var capture: StereoCapture?
    private var usbListener: NWListener?
    private var usb: NWConnection?
    private var usbSending = false
    // The computer picks the camera over USB: byte 2 selects the front depth camera, byte 3 the rear pair.
    // Every new connection starts on the rear pair.
    private var depthCapture: DepthCapture?
    private var depthMode = false
    private let motion = CMMotionManager()

    private func listenForUSB(token: String) {
        guard !token.isEmpty else { return }
        let options = NWParameters.tcp
        options.requiredLocalEndpoint = .hostPort(host: "127.0.0.1", port: 8766)
        guard let listener = try? NWListener(using: options) else { return }
        usbListener = listener
        let credential = Data((token + "\n").utf8)
        listener.newConnectionHandler = { [weak self] connection in
            guard let self else { connection.cancel(); return }
            connection.start(queue: self.queue)
            connection.receive(minimumIncompleteLength: credential.count, maximumLength: credential.count) {
                data, _, _, _ in
                guard self.usbListener === listener, data == credential else { connection.cancel(); return }
                self.usb?.cancel()
                self.usb = connection
                self.usbSending = false
                self.report("Streaming over USB")
                self.setDepthMode(false)
                self.readUSBControl(connection)
            }
        }
        listener.start(queue: queue)
    }

    private func readUSBControl(_ connection: NWConnection) {
        connection.receive(minimumIncompleteLength: 1, maximumLength: 1) { [weak self] data, _, done, error in
            guard let self, self.usb === connection else { return }
            guard !done, error == nil, let command = data?.first, (1...3).contains(command) else {
                self.usb = nil
                self.usbSending = false
                self.sentFirstFrame = false
                connection.cancel()
                return
            }
            if command == 1 { self.focusThenLock() } else { self.setDepthMode(command == 2) }
            self.readUSBControl(connection)
        }
    }

    private var destination: URL?
    private var uploadToken = ""
    private var refocusCount: String?
    private var uploads: [Double: URLSessionDataTask] = [:]
    private var notifications: [NSObjectProtocol] = []
    private var streamID: UUID?
    private var lastTimestamp = -Double.infinity
    private var sentFirstFrame = false
    private var lastNetworkError: String?

    func start(serverURL: String, token: String) {
        guard var address = URLComponents(string: serverURL.trimmingCharacters(in: .whitespacesAndNewlines)),
              ["http", "https"].contains(address.scheme?.lowercased() ?? ""),
              let host = address.host, !host.isEmpty,
              address.user == nil, address.password == nil else {
            status = "Enter an HTTP or HTTPS server URL."
            return
        }
        address.path = "/api/stereo/frame"
        address.query = nil
        address.fragment = nil
        guard let endpoint = address.url else { return }
        let token = token.trimmingCharacters(in: .whitespacesAndNewlines)

        isActive = true
        status = "Starting the rear cameras…"
        queue.async { [self] in
            let id = UUID()
            streamID = id
            switch AVCaptureDevice.authorizationStatus(for: .video) {
            case .authorized:
                open(endpoint: endpoint, token: token)
            case .notDetermined:
                AVCaptureDevice.requestAccess(for: .video) { [weak self] granted in
                    guard let self else { return }
                    self.queue.async {
                        guard self.streamID == id else { return }
                        if granted {
                            self.open(endpoint: endpoint, token: token)
                        } else {
                            self.fail("Allow camera access in Settings to stream stereo frames.")
                        }
                    }
                }
            default:
                fail("Allow camera access in Settings to stream stereo frames.")
            }
        }
    }

    func stop() {
        guard isActive else { return }
        isActive = false
        status = "Stopped."
        queue.async { [self] in close() }
    }

    private func open(endpoint: URL, token: String) {
        do {
            guard let streamID else { return }
            let capture = try configureCapture()
            self.capture = capture
            destination = endpoint
            uploadToken = token
            listenForUSB(token: token)
            lastTimestamp = -Double.infinity
            sentFirstFrame = false
            lastNetworkError = nil
            capture.synchronizer.setDelegate(self, queue: queue)
            let center = NotificationCenter.default
            notifications = [
                center.addObserver(forName: AVCaptureSession.runtimeErrorNotification,
                                   object: capture.session, queue: nil) { [weak self] notification in
                    let detail = (notification.userInfo?[AVCaptureSessionErrorKey] as? NSError)?.localizedDescription
                    self?.queue.async { [weak self] in
                        guard let self, self.streamID == streamID else { return }
                        self.fail(detail ?? "The rear camera session stopped unexpectedly.")
                    }
                },
                center.addObserver(forName: AVCaptureSession.wasInterruptedNotification,
                                   object: capture.session, queue: nil) { [weak self] _ in
                    self?.queue.async { [weak self] in
                        guard let self, self.streamID == streamID else { return }
                        self.fail("Camera access was interrupted. Start streaming again when the cameras are free.")
                    }
                },
            ]
            capture.session.startRunning()
            guard capture.session.isRunning else {
                throw CaptureError(message: "The phone could not start both rear cameras.")
            }
            report("Connecting to \(endpoint.host ?? "server")…")
            focusThenLock()
        } catch {
            fail(error.localizedDescription)
        }
    }

    /// Focus again on whatever is in front of the cameras, then hold it.
    // Focus must be held while tracking: refocusing shifts the field of view and
    // with it the depth estimate. It can only be found once frames are flowing,
    // so autofocus runs briefly and is then locked where it settled.
    private func focusThenLock() {
        guard let device = capture?.device, let id = streamID,
              device.isFocusModeSupported(.continuousAutoFocus) else { return }
        do {
            try device.lockForConfiguration()
            if device.isFocusPointOfInterestSupported { device.focusPointOfInterest = CGPoint(x: 0.5, y: 0.5) }
            device.focusMode = .continuousAutoFocus
            device.unlockForConfiguration()
        } catch { return }
        lockFocusWhenSettled(device, stream: id, started: Date())
    }

    private func lockFocusWhenSettled(_ device: AVCaptureDevice, stream id: UUID, started: Date) {
        queue.asyncAfter(deadline: .now() + 0.1) { [weak self] in
            guard let self, self.streamID == id else { return }
            let elapsed = Date().timeIntervalSince(started)
            // The lens needs a moment to start moving; give up waiting after three seconds.
            if elapsed < 0.6 || (device.isAdjustingFocus && elapsed < 3) {
                self.lockFocusWhenSettled(device, stream: id, started: started)
                return
            }
            guard device.isFocusModeSupported(.locked), (try? device.lockForConfiguration()) != nil else { return }
            device.focusMode = .locked
            device.unlockForConfiguration()
        }
    }

    private func close() {
        streamID = nil
        usbListener?.cancel()
        usbListener = nil
        usb?.cancel()
        usb = nil
        usbSending = false
        uploads.values.forEach { $0.cancel() }
        uploads.removeAll()
        notifications.forEach { NotificationCenter.default.removeObserver($0) }
        notifications.removeAll()
        capture?.synchronizer.setDelegate(nil, queue: nil)
        capture?.session.stopRunning()
        capture = nil
        depthCapture?.synchronizer.setDelegate(nil, queue: nil)
        depthCapture?.session.stopRunning()
        depthCapture = nil
        depthMode = false
        motion.stopDeviceMotionUpdates()
        destination = nil
        uploadToken = ""
        refocusCount = nil
    }

    private func fail(_ message: String) {
        close()
        DispatchQueue.main.async { [weak self] in
            self?.isActive = false
            self?.status = message
        }
    }

    private func report(_ message: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self, isActive else { return }
            status = message
        }
    }

    /// Switch between the rear camera pair and the front depth camera. Only one of them can run at a time.
    private func setDepthMode(_ on: Bool) {
        guard on != depthMode, let capture else { return }
        do {
            if on {
                capture.session.stopRunning()
                let depth = try depthCapture ?? configureDepth()
                depthCapture = depth
                depth.synchronizer.setDelegate(self, queue: queue)
                motion.deviceMotionUpdateInterval = 1.0 / 60
                motion.startDeviceMotionUpdates()
                depth.session.startRunning()
                guard depth.session.isRunning else {
                    throw CaptureError(message: "The front depth camera could not start.")
                }
            } else {
                depthCapture?.session.stopRunning()
                motion.stopDeviceMotionUpdates()
                capture.session.startRunning()
            }
            depthMode = on
            lastTimestamp = -Double.infinity
            report(on ? "Streaming front depth over USB" : "Streaming over USB")
        } catch {
            fail(error.localizedDescription)
        }
    }

    private func configureDepth() throws -> DepthCapture {
        guard let device = AVCaptureDevice.default(.builtInTrueDepthCamera, for: .video, position: .front) else {
            throw CaptureError(message: "This phone has no front depth camera.")
        }
        // The depth sensor is 640 x 480, so the nearest colour format in the same 4:3 shape is the one to use.
        let subtype = { (format: AVCaptureDevice.Format) in CMFormatDescriptionGetMediaSubType(format.formatDescription) }
        let width = { (format: AVCaptureDevice.Format) in CMVideoFormatDescriptionGetDimensions(format.formatDescription).width }
        let score = { (format: AVCaptureDevice.Format) -> Int32 in
            let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            return (size.width * 3 == size.height * 4 ? 0 : 100_000) + abs(size.width - 640)
        }
        let formats = device.formats.filter { format in
            !format.supportedDepthDataFormats.isEmpty &&
                format.videoSupportedFrameRateRanges.contains { $0.minFrameRate <= 30 && $0.maxFrameRate >= 30 }
        }
        guard let format = formats.min(by: { score($0) < score($1) }),
              let depthFormat = format.supportedDepthDataFormats
                .filter({ subtype($0) == kCVPixelFormatType_DepthFloat16 }).max(by: { width($0) < width($1) })
                ?? format.supportedDepthDataFormats.max(by: { width($0) < width($1) }) else {
            throw CaptureError(message: "The front camera offers no video format with depth.")
        }
        let session = AVCaptureSession()
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else {
            throw CaptureError(message: "The front depth camera could not be opened.")
        }
        session.addInput(input)
        let video = AVCaptureVideoDataOutput()
        video.alwaysDiscardsLateVideoFrames = true
        video.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange]
        let depth = AVCaptureDepthDataOutput()
        // Raw readings: the built-in filter smooths over time, which lags a moving hand.
        depth.isFilteringEnabled = false
        depth.alwaysDiscardsLateDepthData = true
        guard session.canAddOutput(video), session.canAddOutput(depth) else {
            throw CaptureError(message: "The front camera could not deliver colour and depth together.")
        }
        session.addOutput(video)
        session.addOutput(depth)
        try device.lockForConfiguration()
        device.activeFormat = format
        device.activeDepthDataFormat = depthFormat
        device.activeVideoMinFrameDuration = CMTime(value: 1, timescale: 30)
        device.activeVideoMaxFrameDuration = CMTime(value: 1, timescale: 30)
        device.unlockForConfiguration()
        guard let videoConnection = video.connection(with: .video),
              let depthConnection = depth.connection(with: .depthData) else {
            throw CaptureError(message: "The front camera did not connect its colour and depth streams.")
        }
        // Both streams in the sensor's own orientation, not mirrored, so they match each other.
        for connection in [videoConnection, depthConnection] {
            if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }
            if connection.isVideoMirroringSupported {
                connection.automaticallyAdjustsVideoMirroring = false
                connection.isVideoMirrored = false
            }
        }
        // Without per-frame intrinsics the depth picture's calibration is used instead (see sendDepth).
        if videoConnection.isCameraIntrinsicMatrixDeliverySupported {
            videoConnection.isCameraIntrinsicMatrixDeliveryEnabled = true
        }
        return DepthCapture(session: session, synchronizer: AVCaptureDataOutputSynchronizer(dataOutputs: [video, depth]),
                            videoOutput: video, depthOutput: depth)
    }

    /// One packet per colour frame: its picture, then the distance in metres of every pixel as 16-bit floats.
    private func sendDepth(_ collection: AVCaptureSynchronizedDataCollection, from capture: DepthCapture) {
        guard depthMode, let usb, !usbSending,
              let video = collection.synchronizedData(for: capture.videoOutput) as? AVCaptureSynchronizedSampleBufferData,
              let depth = collection.synchronizedData(for: capture.depthOutput) as? AVCaptureSynchronizedDepthData,
              !video.sampleBufferWasDropped, !depth.depthDataWasDropped else { return }
        let pts = CMSampleBufferGetPresentationTimeStamp(video.sampleBuffer)
        let calibration = depth.depthData.cameraCalibrationData
        guard pts.seconds.isFinite, pts.seconds > lastTimestamp,
              let color = encode(video.sampleBuffer, camera: "front", maxWidth: 640,
                                 fallback: calibration.map { ($0.intrinsicMatrix, $0.intrinsicMatrixReferenceDimensions) })
        else { return }
        lastTimestamp = pts.seconds
        let depthCalibration = calibration.map { [$0.intrinsicMatrix.columns.0.x, $0.intrinsicMatrix.columns.1.y,
                                                  $0.intrinsicMatrix.columns.2.x, $0.intrinsicMatrix.columns.2.y,
                                                  Float($0.intrinsicMatrixReferenceDimensions.width),
                                                  Float($0.intrinsicMatrixReferenceDimensions.height)] }
        let map = depth.depthData.converting(toDepthDataType: kCVPixelFormatType_DepthFloat16).depthDataMap
        CVPixelBufferLockBaseAddress(map, .readOnly)
        defer { CVPixelBufferUnlockBaseAddress(map, .readOnly) }
        guard let base = CVPixelBufferGetBaseAddress(map) else { return }
        let width = CVPixelBufferGetWidth(map), height = CVPixelBufferGetHeight(map)
        let rowBytes = CVPixelBufferGetBytesPerRow(map)
        var pixels = Data(capacity: width * height * 2)
        for row in 0..<height {
            pixels.append(base.advanced(by: row * rowBytes).assumingMemoryBound(to: UInt8.self), count: width * 2)
        }
        let gravity = motion.deviceMotion.map { [$0.gravity.x, $0.gravity.y, $0.gravity.z] }
        let metadata = DepthMetadata(model: model, hardwareIdentifier: hardwareIdentifier, color: color.intrinsics,
                                     depthWidth: width, depthHeight: height, depthCalibration: depthCalibration,
                                     gravity: gravity,
                                     timestampMs: pts.seconds * 1_000,
                                     captureToUploadMs: captureAge(at: pts, in: capture.session))
        guard let json = try? JSONEncoder().encode(metadata) else { return }
        var body = Data(capacity: 8 + json.count + color.jpeg.count + pixels.count)
        appendChunk(json, to: &body)
        appendChunk(color.jpeg, to: &body)
        body.append(pixels)
        sendOverUSB(body, on: usb)
    }

    private func sendOverUSB(_ body: Data, on usb: NWConnection) {
        var packet = Data()
        appendChunk(body, to: &packet)
        usbSending = true
        usb.send(content: packet, completion: .contentProcessed { [weak self] error in
            guard let self, self.usb === usb else { return }
            self.usbSending = false
            if error != nil {
                self.usb = nil
                self.sentFirstFrame = false
                usb.cancel()
            }
        })
    }

    private func configureCapture() throws -> StereoCapture {
        guard AVCaptureMultiCamSession.isMultiCamSupported else {
            throw CaptureError(message: "This phone does not support multicamera video capture.")
        }
        let virtualTypes: [AVCaptureDevice.DeviceType] = [.builtInDualWideCamera, .builtInTripleCamera, .builtInDualCamera]
        var lastError = CaptureError(message: "No factory-calibrated pair of rear cameras was found.")
        for type in virtualTypes {
            guard let device = AVCaptureDevice.default(type, for: .video, position: .back),
                  let left = device.constituentDevices.first(where: { $0.deviceType == .builtInWideAngleCamera }) else {
                continue
            }
            for rightType in [AVCaptureDevice.DeviceType.builtInUltraWideCamera, .builtInTelephotoCamera] {
                guard let right = device.constituentDevices.first(where: { $0.deviceType == rightType }),
                      let extrinsics = cameraExtrinsics(from: left, to: right) else { continue }
                for frameRate: Int32 in [60, 30] {
                    do {
                        return try configureCapture(device: device, leftType: left.deviceType, rightType: rightType,
                                                    extrinsics: extrinsics, frameRate: frameRate)
                    } catch {
                        lastError = CaptureError(message: error.localizedDescription)
                    }
                }
            }
        }
        throw lastError
    }

    private func configureCapture(device: AVCaptureDevice, leftType: AVCaptureDevice.DeviceType,
                                  rightType: AVCaptureDevice.DeviceType, extrinsics: (center: SIMD3<Float>, rotation: [Float]),
                                  frameRate: Int32) throws -> StereoCapture {
        let session = AVCaptureMultiCamSession()
        session.beginConfiguration()
        defer { session.commitConfiguration() }
        let input = try AVCaptureDeviceInput(device: device)
        guard session.canAddInput(input) else {
            throw CaptureError(message: "The rear camera group could not be opened.")
        }
        session.addInputWithNoConnections(input)
        let frameDuration = CMTime(value: 1, timescale: frameRate)
        let formats = device.formats.filter { format in
            let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
            return format.isMultiCamSupported && size.width <= 1920 && size.width >= 640 &&
                format.videoSupportedFrameRateRanges.contains {
                    $0.minFrameRate <= Double(frameRate) && $0.maxFrameRate >= Double(frameRate)
                }
        }
        guard let format = formats.min(by: { formatScore($0) < formatScore($1) }) else {
            throw CaptureError(message: "No rear camera format supports \(frameRate) fps multicamera capture.")
        }
        try device.lockForConfiguration()
        device.activeFormat = format
        device.activeVideoMinFrameDuration = frameDuration
        device.activeVideoMaxFrameDuration = frameDuration
        // Hold the current camera settings for the duration of capture. Unsupported
        // controls are left alone rather than attempting an invalid configuration.
        // Focus is found and locked once frames are flowing (see focusThenLock).
        if device.isAutoFocusRangeRestrictionSupported { device.autoFocusRangeRestriction = .near }
        if device.isExposureModeSupported(.locked) { device.exposureMode = .locked }
        if device.isWhiteBalanceModeSupported(.locked) { device.whiteBalanceMode = .locked }
        if device.isSmoothAutoFocusSupported { device.isSmoothAutoFocusEnabled = false }
        device.unlockForConfiguration()
        input.videoMinFrameDurationOverride = frameDuration

        // These are the two physical streams of one virtual device. They are hardware synchronized.
        let left = try connect(type: leftType, input: input, session: session)
        let right = try connect(type: rightType, input: input, session: session)
        guard session.hardwareCost <= 1 else {
            throw CaptureError(message: "Both rear cameras exceeded the phone’s capture bandwidth.")
        }
        let synchronizer = AVCaptureDataOutputSynchronizer(dataOutputs: [left, right])
        return StereoCapture(device: device, session: session, synchronizer: synchronizer, leftOutput: left, rightOutput: right,
                             rightName: rightType == .builtInUltraWideCamera ? "ultrawide" : "telephoto",
                             translation: extrinsics.center, rightRotation: extrinsics.rotation)
    }

    private func formatScore(_ format: AVCaptureDevice.Format) -> Int {
        let size = CMVideoFormatDescriptionGetDimensions(format.formatDescription)
        return abs(Int(size.width) - 1280) + (format.isVideoBinned ? 0 : 100)
    }

    private func connect(type: AVCaptureDevice.DeviceType, input: AVCaptureDeviceInput,
                         session: AVCaptureMultiCamSession) throws -> AVCaptureVideoDataOutput {
        guard let port = input.ports(for: .video, sourceDeviceType: type, sourceDevicePosition: .back).first else {
            throw CaptureError(message: "The phone did not expose both physical rear video streams.")
        }
        let output = AVCaptureVideoDataOutput()
        output.alwaysDiscardsLateVideoFrames = true
        output.automaticallyConfiguresOutputBufferDimensions = false
        output.videoSettings = [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange]
        guard session.canAddOutput(output) else {
            throw CaptureError(message: "The phone could not add the second rear video output.")
        }
        session.addOutputWithNoConnections(output)
        let connection = AVCaptureConnection(inputPorts: [port], output: output)
        guard session.canAddConnection(connection) else {
            throw CaptureError(message: "A physical rear camera could not be connected.")
        }
        session.addConnection(connection)
        connection.preferredVideoStabilizationMode = .off
        if connection.isVideoRotationAngleSupported(0) { connection.videoRotationAngle = 0 }
        if connection.isVideoMirroringSupported {
            connection.automaticallyAdjustsVideoMirroring = false
            connection.isVideoMirrored = false
        }
        guard connection.isCameraIntrinsicMatrixDeliverySupported else {
            throw CaptureError(message: "A rear camera did not expose intrinsics for its video frames.")
        }
        connection.isCameraIntrinsicMatrixDeliveryEnabled = true
        return output
    }

    private func cameraExtrinsics(from left: AVCaptureDevice, to right: AVCaptureDevice)
        -> (center: SIMD3<Float>, rotation: [Float])? {
        guard let data = AVCaptureDevice.extrinsicMatrix(from: left, to: right),
              data.count == MemoryLayout<simd_float4x3>.size else { return nil }
        let transform = data.withUnsafeBytes { $0.loadUnaligned(as: simd_float4x3.self) }
        let rotation = simd_float3x3(columns: (transform.columns.0, transform.columns.1, transform.columns.2))
        // Apple supplies X_right = R * X_left + t, with t in mm. Invert it at the right camera center.
        let center = -(rotation.transpose * transform.columns.3) / 1_000
        guard center.x.isFinite, center.y.isFinite, center.z.isFinite,
              simd_length(SIMD2(center.x, center.y)) > 0.001 else { return nil }
        // Send the left-to-right rotation in row-major order.
        let rows = (0..<3).flatMap { row in (0..<3).map { column in rotation[column][row] } }
        guard rows.allSatisfy(\.isFinite) else { return nil }
        return (center, rows)
    }

    func dataOutputSynchronizer(_ synchronizer: AVCaptureDataOutputSynchronizer,
                                didOutput collection: AVCaptureSynchronizedDataCollection) {
        if let depthCapture, depthCapture.synchronizer === synchronizer {
            sendDepth(collection, from: depthCapture)
            return
        }
        guard let capture, capture.synchronizer === synchronizer, let destination, let streamID,
              !usbSending, usb != nil || uploads.count < 2,
              let left = collection.synchronizedData(for: capture.leftOutput) as? AVCaptureSynchronizedSampleBufferData,
              let right = collection.synchronizedData(for: capture.rightOutput) as? AVCaptureSynchronizedSampleBufferData,
              !left.sampleBufferWasDropped, !right.sampleBufferWasDropped else { return }
        let leftPTS = CMSampleBufferGetPresentationTimeStamp(left.sampleBuffer)
        let leftTime = leftPTS.seconds
        let rightTime = CMSampleBufferGetPresentationTimeStamp(right.sampleBuffer).seconds
        guard leftTime.isFinite, rightTime.isFinite, abs(leftTime - rightTime) <= 0.004,
              leftTime > lastTimestamp else { return }
        lastTimestamp = leftTime
        let callbackAge = captureAge(at: leftPTS, in: capture.session)

        guard let leftFrame = encode(left.sampleBuffer, camera: "wide"),
              let rightFrame = encode(right.sampleBuffer, camera: capture.rightName) else {
            report("Waiting for video frames with camera intrinsics…")
            return
        }
        let translation = capture.translation
        let metadata = FrameMetadata(model: model, hardwareIdentifier: hardwareIdentifier,
                                     left: leftFrame.intrinsics, right: rightFrame.intrinsics,
                                     translationMeters: [translation.x, translation.y, translation.z],
                                     rightRotation: capture.rightRotation, timestampMs: leftTime * 1_000,
                                     captureToCallbackMs: callbackAge,
                                     captureToUploadMs: captureAge(at: leftPTS, in: capture.session))
        guard let json = try? JSONEncoder().encode(metadata) else { return }
        var body = Data(capacity: 8 + json.count + leftFrame.jpeg.count + rightFrame.jpeg.count)
        appendChunk(json, to: &body)
        appendChunk(leftFrame.jpeg, to: &body)
        body.append(rightFrame.jpeg)

        if let usb {
            sendOverUSB(body, on: usb)
            return
        }

        var request = URLRequest(url: destination)
        request.httpMethod = "POST"
        request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
        request.setValue(streamID.uuidString, forHTTPHeaderField: "X-Stereo-Stream")
        if !uploadToken.isEmpty { request.setValue(uploadToken, forHTTPHeaderField: "X-Stereo-Token") }
        request.httpBody = body
        let rightCameraName = capture.rightName
        let task = network.dataTask(with: request) { [weak self] _, response, error in
            guard let self else { return }
            let errorMessage = error?.localizedDescription
            let statusCode = (response as? HTTPURLResponse)?.statusCode
            let refocusCount = (response as? HTTPURLResponse)?.value(forHTTPHeaderField: "X-Stereo-Refocus")
            self.queue.async {
                guard self.streamID == streamID else { return }
                self.uploads.removeValue(forKey: leftTime)
                guard self.usb == nil else { return }
                if let statusCode, (200..<300).contains(statusCode) {
                    if !self.sentFirstFrame || self.lastNetworkError != nil {
                        let baseline = String(format: "%.1f", simd_length(translation) * 1_000)
                        self.report("Streaming wide + \(rightCameraName) · \(baseline) mm baseline")
                    }
                    self.sentFirstFrame = true
                    self.lastNetworkError = nil
                    // The computer's Refocus button raises this count.
                    if let refocusCount, refocusCount != self.refocusCount {
                        if self.refocusCount != nil { self.focusThenLock() }
                        self.refocusCount = refocusCount
                    }
                } else {
                    let message: String
                    if statusCode == 401 || statusCode == 403 {
                        message = "Server rejected the stereo token. Stop streaming and check the token."
                    } else {
                        message = errorMessage ?? statusCode.map { "Server returned HTTP \($0)." } ?? "No server response."
                    }
                    if self.lastNetworkError != message { self.report(message) }
                    self.lastNetworkError = message
                }
            }
        }
        uploads[leftTime] = task
        task.resume()
    }

    private func appendChunk(_ bytes: Data, to body: inout Data) {
        var length = UInt32(bytes.count).bigEndian
        withUnsafeBytes(of: &length) { body.append(contentsOf: $0) }
        body.append(bytes)
    }

    private func captureAge(at pts: CMTime, in session: AVCaptureSession) -> Double? {
        guard let clock = session.synchronizationClock else { return nil }
        let host = CMClockGetHostTimeClock()
        let captured = CMSyncConvertTime(pts, from: clock, to: host)
        let age = CMTimeSubtract(CMClockGetTime(host), captured).seconds * 1_000
        return age.isFinite && (0...1_000).contains(age) ? age : nil
    }

    /// `fallback` is a calibration to use when the frame carries none: its matrix and the picture size it refers to.
    private func encode(_ sample: CMSampleBuffer, camera: String, maxWidth: Int = 832,
                        fallback: (matrix: simd_float3x3, reference: CGSize)? = nil)
        -> (intrinsics: CameraIntrinsics, jpeg: Data)? {
        guard let pixels = CMSampleBufferGetImageBuffer(sample) else { return nil }
        let width = CVPixelBufferGetWidth(pixels)
        let height = CVPixelBufferGetHeight(pixels)
        var matrix: simd_float3x3
        if let data = CMGetAttachment(sample, key: kCMSampleBufferAttachmentKey_CameraIntrinsicMatrix,
                                      attachmentModeOut: nil) as? Data,
           data.count == MemoryLayout<simd_float3x3>.size {
            matrix = data.withUnsafeBytes { $0.loadUnaligned(as: simd_float3x3.self) }
        } else if let fallback, fallback.reference.width > 0 {
            let scale = Float(width) / Float(fallback.reference.width)
            matrix = fallback.matrix
            matrix.columns.0.x *= scale
            matrix.columns.1.y *= scale
            matrix.columns.2.x *= scale
            matrix.columns.2.y *= scale
        } else {
            return nil
        }
        // Keep enough samples for the 480-pixel common field of view without
        // paying for extra pixels in the encoder, link, and JPEG decoder.
        let jpegWidth = min(maxWidth, width)
        let jpegHeight = Int((Double(jpegWidth) * Double(height) / Double(width)).rounded())
        let scaleX = CGFloat(jpegWidth) / CGFloat(width)
        let scaleY = CGFloat(jpegHeight) / CGFloat(height)
        // Apple measures from the image corner. The browser indexes pixel centers from zero.
        let intrinsics = CameraIntrinsics(width: jpegWidth, height: jpegHeight,
                                          fx: matrix.columns.0.x * Float(scaleX), fy: matrix.columns.1.y * Float(scaleY),
                                          cx: matrix.columns.2.x * Float(scaleX) - 0.5,
                                          cy: matrix.columns.2.y * Float(scaleY) - 0.5,
                                          camera: camera)
        guard intrinsics.fx.isFinite, intrinsics.fy.isFinite, intrinsics.cx.isFinite, intrinsics.cy.isFinite,
              intrinsics.fx > 0, intrinsics.fy > 0 else { return nil }
        let bounds = CGRect(x: 0, y: 0, width: jpegWidth, height: jpegHeight)
        let image = CIImage(cvPixelBuffer: pixels)
            .transformed(by: CGAffineTransform(scaleX: scaleX, y: scaleY))
            .cropped(to: bounds)
        let quality = CIImageRepresentationOption(rawValue: kCGImageDestinationLossyCompressionQuality as String)
        guard let jpeg = imageContext.jpegRepresentation(of: image, colorSpace: colorSpace,
                                                         options: [quality: 0.86]) else { return nil }
        return (intrinsics, jpeg)
    }
}
