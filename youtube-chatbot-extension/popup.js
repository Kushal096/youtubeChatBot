document.getElementById("getVideo").addEventListener("click", async () => {

    const [tab] = await chrome.tabs.query({
        active: true,
        currentWindow: true
    });

    chrome.tabs.sendMessage(
        tab.id,
        { type: "GET_VIDEO_ID" },
        async (response) => {

            document.getElementById("videoId").innerText =
                "Video ID: " + response.videoId;
            await fetchTranscript(response.videoId);
        }
    );

});

async function fetchTranscript(videoId){

    const res = await fetch(
        `http://127.0.0.1:8000/transcript/${videoId}`,
        {
            method: "POST"
        }
    );

    const data = await res.json();

    console.log(data);
}