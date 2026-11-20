import AVFoundation
import Foundation
import ImageIO
import UniformTypeIdentifiers
import VideoToolbox

struct ImportError: LocalizedError {
    let errorDescription: String?

    init(_ message: String) {
        errorDescription = message
    }
}

struct Options {
    let movie: URL
    let endpoint: URL
    let start: Double
    let play: Bool
    let packetFile: URL?

    static let usage = "Usage: swift scripts/spatial-stereo.swift clip.mov [server URL] [--at seconds] [--play | --packet path]"

    init(arguments: [String]) throws {
        var arguments = ArraySlice(arguments)
        guard let path = arguments.popFirst(), !path.hasPrefix("--") else {
            throw ImportError(Self.usage)
        }
        movie = URL(fileURLWithPath: path)

        var server = "http://127.0.0.1:8765"
        if let argument = arguments.first, !argument.hasPrefix("--") {
            server = argument
            arguments.removeFirst()
        }
        guard let url = URL(string: server),
              let scheme = url.scheme?.lowercased(), ["http", "https"].contains(scheme),
              url.host != nil, url.query == nil, url.fragment == nil else {
            throw ImportError("Provide an HTTP or HTTPS server URL, such as http://127.0.0.1:8765.")
        }
        endpoint = url.appending(path: "api/stereo/frame")

        var start: Double?
        var play = false
        var packetFile: URL?
        while let argument = arguments.popFirst() {
            switch argument {
            case "--at" where start == nil:
                guard let value = arguments.popFirst().flatMap(Double.init), value.isFinite, value >= 0 else {
                    throw ImportError("--at requires a nonnegative time in seconds.")
                }
                start = value
            case "--play" where !play:
                play = true
            case "--packet" where packetFile == nil:
                guard let path = arguments.popFirst(), !path.hasPrefix("--") else {
                    throw ImportError("--packet requires a destination file.")
                }
                packetFile = URL(fileURLWithPath: path)
            default:
                throw ImportError(Self.usage)
            }
        }
        self.start = start ?? 0
        self.play = play
        self.packetFile = packetFile
        if play, packetFile != nil {
            throw ImportError("--packet writes one stereo pair. Use --at to select a frame.")
        }
        if packetFile?.standardizedFileURL == movie.standardizedFileURL {
            throw ImportError("Use a different file for the stereo packet.")
        }
    }
}

struct Camera: Encodable {
    let width: Int
    let height: Int
    let fx: Double
    let fy: Double
    let cx: Double
    let cy: Double
    let camera: String
}

struct FrameMetadata: Encodable {
    let model: String
    let left: Camera
    let right: Camera
    let translationMeters: [Double]
    let timestampMs: Double
    let disparityAdjustment: Double?
    let source = "spatial-video"
    let calibrationSource = "Spatial video FOV and baseline"
}

struct SpatialCalibration {
    let model: String
    let baseline: Double
    let horizontalFov: Double
    let adjustment: Double?

    func encodePair(left: CVPixelBuffer, right: CVPixelBuffer, seconds: Double) throws -> Data {
        try autoreleasepool {
            let (leftCamera, leftJpeg) = try encodedEye(left, name: "Left view", horizontalFov: horizontalFov)
            let (rightCamera, rightJpeg) = try encodedEye(right, name: "Right view", horizontalFov: horizontalFov)
            let metadata = FrameMetadata(
                model: model, left: leftCamera, right: rightCamera, translationMeters: [baseline, 0, 0],
                timestampMs: seconds * 1_000, disparityAdjustment: adjustment
            )
            return try packet(metadata: metadata, left: leftJpeg, right: rightJpeg)
        }
    }
}

struct StereoPlayback {
    let options: Options
    private var offset: Double?

    init(options: Options) {
        self.options = options
    }

    mutating func post(_ bytes: Data, seconds: Double) async throws {
        if let file = options.packetFile {
            try bytes.write(to: file, options: .atomic)
            return
        }
        let now = ProcessInfo.processInfo.systemUptime
        let start = offset ?? now - seconds
        offset = start
        let delay = start + seconds - now
        if options.play, delay > 0 {
            try await Task.sleep(for: .seconds(delay))
        }
        try await send(bytes, to: options.endpoint)
    }
}

func encodedEye(
    _ buffer: CVPixelBuffer,
    name: String,
    horizontalFov: Double
) throws -> (Camera, Data) {
    let sourceWidth = CVPixelBufferGetWidth(buffer)
    let sourceHeight = CVPixelBufferGetHeight(buffer)
    let full = CGRect(x: 0, y: 0, width: sourceWidth, height: sourceHeight)
    let clean = CVImageBufferGetCleanRect(buffer).intersection(full)
    let display = CVImageBufferGetDisplaySize(buffer)
    guard !clean.isEmpty, display.width.isFinite, display.height.isFinite,
          display.width > 0, display.height > 0 else {
        throw ImportError("The spatial video contains an invalid camera image size.")
    }
    guard CVPixelBufferGetPixelFormatType(buffer) == kCVPixelFormatType_32BGRA else {
        throw ImportError("The decoder did not produce BGRA pixels for the \(name) spatial view.")
    }

    let scale = min(1, 960 / max(display.width, display.height))
    let width = Int((display.width * scale).rounded())
    let height = Int((display.height * scale).rounded())
    guard width > 0, height > 0 else {
        throw ImportError("The spatial video's aspect ratio is invalid.")
    }
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    guard CVPixelBufferLockBaseAddress(buffer, .readOnly) == kCVReturnSuccess else {
        throw ImportError("Could not read the \(name) spatial view.")
    }
    defer { CVPixelBufferUnlockBaseAddress(buffer, .readOnly) }
    let color = CGColorSpace(name: CGColorSpace.sRGB)!
    let sourceColor = CVImageBufferGetColorSpace(buffer)?.takeUnretainedValue() ?? color
    let info = CGBitmapInfo.byteOrder32Little.union(CGBitmapInfo(rawValue: CGImageAlphaInfo.noneSkipFirst.rawValue))
    // The pixel buffer stays locked until the image is drawn into the output bitmap.
    guard let address = CVPixelBufferGetBaseAddress(buffer),
          let data = CFDataCreateWithBytesNoCopy(nil, address.assumingMemoryBound(to: UInt8.self), stride * sourceHeight, kCFAllocatorNull),
          let provider = CGDataProvider(data: data),
          let image = CGImage(width: sourceWidth, height: sourceHeight, bitsPerComponent: 8, bitsPerPixel: 32,
                              bytesPerRow: stride, space: sourceColor, bitmapInfo: info, provider: provider,
                              decode: nil, shouldInterpolate: true, intent: .defaultIntent),
          let bitmap = CGContext(data: nil, width: width, height: height, bitsPerComponent: 8,
                                 bytesPerRow: 0, space: color, bitmapInfo: info.rawValue) else {
        throw ImportError("Could not encode the \(name) spatial view as JPEG.")
    }
    let scaleX = Double(width) / clean.width
    let scaleY = Double(height) / clean.height
    bitmap.interpolationQuality = .high
    bitmap.draw(image, in: CGRect(x: -clean.minX * scaleX, y: -clean.minY * scaleY,
                                  width: full.width * scaleX, height: full.height * scaleY))
    let output = NSMutableData()
    guard let jpegImage = bitmap.makeImage(),
          let destination = CGImageDestinationCreateWithData(output, UTType.jpeg.identifier as CFString, 1, nil) else {
        throw ImportError("Could not encode the \(name) spatial view as JPEG.")
    }
    CGImageDestinationAddImage(destination, jpegImage, [kCGImageDestinationLossyCompressionQuality: 0.88] as CFDictionary)
    guard CGImageDestinationFinalize(destination) else {
        throw ImportError("Could not finish the \(name) JPEG.")
    }

    // Apple spatial media recommends a centered optical axis. The display
    // dimensions apply any source pixel aspect ratio before the pinhole fit.
    let focal = display.width / (2 * tan(horizontalFov / 2))
    let camera = Camera(
        width: width, height: height,
        fx: focal * Double(width) / display.width,
        fy: focal * Double(height) / display.height,
        cx: Double(width - 1) / 2, cy: Double(height - 1) / 2,
        camera: name
    )
    return (camera, output as Data)
}

func packet(metadata: FrameMetadata, left: Data, right: Data) throws -> Data {
    let json = try JSONEncoder().encode(metadata)
    var bytes = Data(capacity: 8 + json.count + left.count + right.count)
    var jsonSize = UInt32(json.count).bigEndian
    var leftSize = UInt32(left.count).bigEndian
    withUnsafeBytes(of: &jsonSize) { bytes.append(contentsOf: $0) }
    bytes.append(json)
    withUnsafeBytes(of: &leftSize) { bytes.append(contentsOf: $0) }
    bytes.append(left)
    bytes.append(right)
    return bytes
}

func send(_ body: Data, to endpoint: URL) async throws {
    var request = URLRequest(url: endpoint, timeoutInterval: 5)
    request.httpMethod = "POST"
    request.httpBody = body
    request.setValue("application/octet-stream", forHTTPHeaderField: "Content-Type")
    if let token = ProcessInfo.processInfo.environment["STEREO_TOKEN"], !token.isEmpty {
        request.setValue(token, forHTTPHeaderField: "X-Stereo-Token")
    }
    let (data, response) = try await URLSession.shared.data(for: request)
    guard let http = response as? HTTPURLResponse else {
        throw ImportError("The stereo server did not return an HTTP response.")
    }
    guard (200..<300).contains(http.statusCode) else {
        let detail = String(decoding: data.prefix(300), as: UTF8.self)
        throw ImportError("The stereo server returned HTTP \(http.statusCode). \(detail)")
    }
}

func softwareEye(_ data: Data, width: Int, height: Int, column: Int) throws -> CVPixelBuffer {
    var buffer: CVPixelBuffer?
    guard CVPixelBufferCreate(nil, width, height, kCVPixelFormatType_32BGRA, nil, &buffer) == kCVReturnSuccess,
          let buffer, CVPixelBufferLockBaseAddress(buffer, []) == kCVReturnSuccess else {
        throw ImportError("Could not allocate pixels for the decoded spatial frame.")
    }
    defer { CVPixelBufferUnlockBaseAddress(buffer, []) }
    guard let destination = CVPixelBufferGetBaseAddress(buffer) else {
        throw ImportError("Could not access pixels for the decoded spatial frame.")
    }
    let stride = CVPixelBufferGetBytesPerRow(buffer)
    let rowBytes = width * 4
    data.withUnsafeBytes { (source: UnsafeRawBufferPointer) in
        let address = source.baseAddress!
        for row in 0..<height {
            destination.advanced(by: row * stride).copyMemory(
                from: address.advanced(by: (row * 2 + column) * rowBytes), byteCount: rowBytes
            )
        }
    }
    return buffer
}

func importWithFFmpeg(
    _ options: Options,
    calibration: SpatialCalibration,
    format: CMFormatDescription
) async throws -> Int {
    let size = CMVideoFormatDescriptionGetPresentationDimensions(format, usePixelAspectRatio: true, useCleanAperture: true)
    guard size.width.isFinite, size.height.isFinite, size.width > 0, size.height > 0 else {
        throw ImportError("The file has an invalid display size.")
    }
    let scale = min(1, 960 / max(size.width, size.height))
    let width = Int((size.width * scale).rounded())
    let height = Int((size.height * scale).rounded())
    guard width > 0, height > 0 else { throw ImportError("The spatial video's aspect ratio is invalid.") }

    let fps = 12
    let rateFilter = options.play ? ",fps=fps=\(fps):start_time=0" : ""
    let resize = "scale=\(width):\(height):flags=lanczos,setsar=1,format=bgra"
    let filter = "[0:v:vpos:left]\(resize)[left];[0:v:vpos:right]\(resize)[right];"
        + "[left][right]hstack=inputs=2:shortest=1\(rateFilter)[pair]"
    let process = Process()
    process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
    process.arguments = [
        "ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-noautorotate",
        "-ss", String(options.start), "-i", options.movie.path,
        "-filter_complex", filter, "-map", "[pair]",
    ] + (options.play ? [] : ["-frames:v", "1"]) + ["-f", "rawvideo", "pipe:1"]
    let output = Pipe()
    let handle = output.fileHandleForReading
    process.standardOutput = output
    process.standardError = FileHandle.standardError
    try process.run()
    defer {
        try? handle.close()
        if process.isRunning { process.terminate() }
    }
    var playback = StereoPlayback(options: options)
    var sent = 0
    let frameLength = width * height * 8
    while true {
        var pair = Data()
        pair.reserveCapacity(frameLength)
        while pair.count < frameLength, let chunk = try handle.read(upToCount: frameLength - pair.count), !chunk.isEmpty {
            pair.append(chunk)
        }
        if pair.isEmpty { break }
        guard pair.count == frameLength else { throw ImportError("FFmpeg returned an incomplete stereo frame.") }

        let left = try softwareEye(pair, width: width, height: height, column: 0)
        let right = try softwareEye(pair, width: width, height: height, column: 1)
        let seconds = options.start + Double(sent) / Double(fps)
        let bytes = try calibration.encodePair(left: left, right: right, seconds: seconds)
        try await playback.post(bytes, seconds: seconds)
        sent += 1
    }
    process.waitUntilExit()
    guard process.terminationStatus == 0, sent > 0 else {
        throw ImportError("Could not decode both stereo views. The software fallback requires FFmpeg with multiview HEVC support.")
    }
    return sent
}

func importStereo(_ options: Options) async throws {
    guard FileManager.default.isReadableFile(atPath: options.movie.path) else {
        throw ImportError("Cannot read \(options.movie.path).")
    }
    let asset = AVURLAsset(url: options.movie)
    guard let track = try await asset.loadTracks(withMediaCharacteristic: .containsStereoMultiviewVideo).first else {
        throw ImportError("This file does not contain both views. Export the original spatial MOV from Photos.")
    }
    guard let format = try await track.load(.formatDescriptions).first else {
        throw ImportError("The stereo video format description is missing.")
    }
    guard let baseline = format.extensions[kCMFormatDescriptionExtension_StereoCameraBaseline] as? NSNumber,
          baseline.doubleValue > 0,
          let fov = format.extensions[kCMFormatDescriptionExtension_HorizontalFieldOfView] as? NSNumber,
          fov.doubleValue > 0, fov.doubleValue < 180_000 else {
        throw ImportError("The file is missing a positive stereo baseline or a valid horizontal field of view.")
    }
    if #available(macOS 15, *),
       let projection = format.extensions[kCMFormatDescriptionExtension_ProjectionKind] as? String,
       projection != kCMFormatDescriptionProjectionKind_Rectilinear as String {
        throw ImportError("The stereo overlay requires rectilinear spatial video.")
    }
    // This describes a visionOS window presentation shift. Decoded eye pixels
    // are unshifted and use raw correspondence disparity for metric depth.
    let adjustment = (format.extensions[kCMFormatDescriptionExtension_HorizontalDisparityAdjustment]
        as? NSNumber).map { $0.doubleValue / 10_000 }

    let assetMetadata = try await asset.load(.metadata)
    let modelItem = AVMetadataItem.metadataItems(from: assetMetadata, filteredByIdentifier: .quickTimeMetadataModel).first
    let model = try await modelItem?.load(.stringValue) ?? "Spatial video"
    let calibration = SpatialCalibration(
        model: model, baseline: baseline.doubleValue / 1_000_000,
        horizontalFov: fov.doubleValue * .pi / 180_000, adjustment: adjustment
    )
    let duration = try await asset.load(.duration)
    guard options.start < duration.seconds else {
        throw ImportError("The requested time is outside the video.")
    }
    let nativeCount = try await importWithAVFoundation(options, asset: asset, track: track,
                                                       format: format, duration: duration, calibration: calibration)
    let count: Int
    if nativeCount == 0 {
        count = try await importWithFFmpeg(options, calibration: calibration, format: format)
    } else {
        count = nativeCount
    }
    if let file = options.packetFile {
        print("Wrote a stereo pair from \(model) to \(file.path).")
    } else {
        print("Sent \(count) stereo \(count == 1 ? "pair" : "pairs") from \(model) to \(options.endpoint.absoluteString).")
    }
}

func importWithAVFoundation(
    _ options: Options,
    asset: AVURLAsset,
    track: AVAssetTrack,
    format: CMFormatDescription,
    duration: CMTime,
    calibration: SpatialCalibration
) async throws -> Int {
    let ids = Set(format.tagCollections?.flatMap { $0 }.compactMap { $0.value(onlyIfMatching: .videoLayerID) } ?? [])
    guard ids.count >= 2 else { return 0 }
    let reader = try AVAssetReader(asset: asset)
    if options.start > 0 {
        let start = CMTime(seconds: options.start, preferredTimescale: 600_000)
        reader.timeRange = CMTimeRange(start: start, end: duration)
    }
    let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
        kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32BGRA,
        AVVideoDecompressionPropertiesKey: [
            kVTDecompressionPropertyKey_RequestedMVHEVCVideoLayerIDs: ids.sorted() as CFArray,
        ],
    ])
    output.alwaysCopiesSampleData = false
    guard reader.canAdd(output) else { return 0 }
    reader.add(output)
    guard reader.startReading() else { return 0 }
    defer { reader.cancelReading() }

    var playback = StereoPlayback(options: options)
    var lastTimestamp = -Double.infinity
    var sent = 0
    while let sample = output.copyNextSampleBuffer() {
        let seconds = sample.presentationTimeStamp.seconds
        guard seconds.isFinite, seconds >= 0, seconds - lastTimestamp >= 1.0 / 12 else { continue }
        guard let tags = sample.taggedBuffers,
              let leftView = tags.first(where: { $0.tags.contains(.stereoView(.leftEye)) }),
              let rightView = tags.first(where: { $0.tags.contains(.stereoView(.rightEye)) }),
              case let .pixelBuffer(leftBuffer) = leftView.buffer,
              case let .pixelBuffer(rightBuffer) = rightView.buffer,
              CVPixelBufferGetPixelFormatType(leftBuffer) == kCVPixelFormatType_32BGRA,
              CVPixelBufferGetPixelFormatType(rightBuffer) == kCVPixelFormatType_32BGRA else {
            continue
        }
        let bytes = try calibration.encodePair(left: leftBuffer, right: rightBuffer, seconds: seconds)
        try await playback.post(bytes, seconds: seconds)
        sent += 1
        lastTimestamp = seconds
        if !options.play { break }
    }
    if sent > 0, reader.status == .failed, let error = reader.error { throw error }
    return sent
}

do {
    if CommandLine.arguments.dropFirst().first == "--help" {
        print(Options.usage)
    } else {
        try await importStereo(Options(arguments: Array(CommandLine.arguments.dropFirst())))
    }
} catch {
    FileHandle.standardError.write(Data("spatial-stereo: \(error.localizedDescription)\n".utf8))
    exit(1)
}
