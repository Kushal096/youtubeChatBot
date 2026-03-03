function getVideoId() {
    const url = window.location.href;
    const params = new URL(url).searchParams;
    return params.get("v");
}

chrome.runtime.onMessage.addListener((request, sender, sendResponse) => {

    if (request.type === "GET_VIDEO_ID") {

        const videoId = getVideoId();

        sendResponse({ videoId: videoId });
    }

});