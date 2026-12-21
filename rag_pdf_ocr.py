"""Run Apple Vision OCR on a single PDF page in a bounded subprocess."""
import io
import sys


def recognize_page(path, page_index):
    from Foundation import NSData
    import pypdfium2
    import Quartz
    import Vision

    with pypdfium2.PdfDocument(path) as document:
        page = document[page_index]
        scale = min(3, 3000 / max(page.get_size()))
        bitmap = page.render(scale=scale)
        with io.BytesIO() as image_bytes:
            bitmap.to_pil().save(image_bytes, format="PNG")
            image = image_bytes.getvalue()

    request = Vision.VNRecognizeTextRequest.alloc().init()
    request.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelAccurate)
    request.setRecognitionLanguages_(["en-US"])
    data = NSData.dataWithBytes_length_(image, len(image))
    image_source = Quartz.CGImageSourceCreateWithData(data, None)
    if image_source is None:
        raise RuntimeError("Could not decode the rendered PDF page")
    cg_image = Quartz.CGImageSourceCreateImageAtIndex(image_source, 0, None)
    if cg_image is None:
        raise RuntimeError("Could not load the rendered PDF page")
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_orientation_options_(cg_image, 1, None)
    ok, error = handler.performRequests_error_([request], None)
    if not ok:
        raise RuntimeError(f"Vision OCR failed: {error}")
    lines = []
    for observation in request.results() or []:
        choices = observation.topCandidates_(1)
        if choices:
            lines.append(str(choices[0].string()))
    return "\n".join(lines)


if __name__ == "__main__":
    print(recognize_page(sys.argv[1], int(sys.argv[2])))
