"""Official YouTube Data API channel and video metadata fetching."""

import os
from dataclasses import dataclass
from typing import Any

from googleapiclient.discovery import build

from modules.validators import CHANNEL_ID_PATTERN, normalize_channel_input


class YouTubeConfigurationError(RuntimeError):
    """Raised when YouTube API credentials are unavailable."""


class YouTubeFetchError(RuntimeError):
    """Raised when YouTube API retrieval fails."""


@dataclass
class ChannelSnapshot:
    channel_id: str
    title: str
    description: str
    custom_url: str
    subscriber_count: int | None
    view_count: int | None
    video_count: int | None
    thumbnail_url: str
    uploads_playlist_id: str


class YouTubeFetcher:
    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.getenv("YOUTUBE_API_KEY")
        if not self.api_key:
            raise YouTubeConfigurationError(
                "YOUTUBE_API_KEY is not configured. Add it to a local .env file."
            )
        self.youtube = build("youtube", "v3", developerKey=self.api_key, cache_discovery=False)

    def fetch_channel(
        self,
        reference: str,
        video_limit: int = 12,
    ) -> tuple[ChannelSnapshot, list[dict[str, Any]]]:
        lookup = normalize_channel_input(reference)
        if not lookup:
            raise YouTubeFetchError("Enter a valid YouTube channel URL, handle, or channel ID.")

        if CHANNEL_ID_PATTERN.match(lookup):
            channel_response = self.youtube.channels().list(
                part="snippet,statistics,contentDetails",
                id=lookup,
                maxResults=1,
            ).execute()
        elif lookup.startswith("@"):
            channel_response = self.youtube.channels().list(
                part="snippet,statistics,contentDetails",
                forHandle=lookup,
                maxResults=1,
            ).execute()
        else:
            channel_response = self.youtube.channels().list(
                part="snippet,statistics,contentDetails",
                forUsername=lookup,
                maxResults=1,
            ).execute()
            if not channel_response.get("items"):
                search_response = self.youtube.search().list(
                    part="snippet",
                    q=lookup,
                    type="channel",
                    maxResults=10,
                ).execute()
                channel_ids = [
                    item["snippet"].get("channelId")
                    for item in search_response.get("items", [])
                    if item["snippet"].get("channelId")
                ]
                if channel_ids:
                    candidates = self.youtube.channels().list(
                        part="snippet,statistics,contentDetails",
                        id=",".join(channel_ids),
                        maxResults=10,
                    ).execute()
                    channel_items = candidates.get("items", [])
                    lookup_key = lookup.lower().lstrip("@")
                    channel_response = {
                        "items": [
                            item
                            for item in channel_items
                            if lookup_key
                            in {
                                item.get("snippet", {}).get("title", "").lower(),
                                item.get("snippet", {}).get("customUrl", "")
                                .lower()
                                .lstrip("@"),
                            }
                        ]
                        or channel_items[:1]
                    }

        items = channel_response.get("items", [])
        if not items:
            raise YouTubeFetchError(
                "The channel could not be found. Check the handle or use the channel ID."
            )

        channel = items[0]
        snippet = channel.get("snippet", {})
        statistics = channel.get("statistics", {})
        thumbnails = snippet.get("thumbnails", {})
        thumbnail_url = next(
            (
                thumbnails[size]["url"]
                for size in ("high", "medium", "default")
                if size in thumbnails
            ),
            "",
        )
        snapshot = ChannelSnapshot(
            channel_id=channel["id"],
            title=snippet.get("title", "Unknown channel"),
            description=snippet.get("description", ""),
            custom_url=snippet.get("customUrl", ""),
            subscriber_count=self._optional_int(statistics.get("subscriberCount")),
            view_count=self._optional_int(statistics.get("viewCount")),
            video_count=self._optional_int(statistics.get("videoCount")),
            thumbnail_url=thumbnail_url,
            uploads_playlist_id=channel["contentDetails"]["relatedPlaylists"]["uploads"],
        )
        videos = self._fetch_playlist_videos(snapshot.uploads_playlist_id, video_limit)
        return snapshot, videos

    def _fetch_playlist_videos(
        self,
        playlist_id: str,
        video_limit: int,
    ) -> list[dict[str, Any]]:
        videos: list[dict[str, Any]] = []
        page_token = None

        while len(videos) < video_limit:
            page_size = min(50, video_limit - len(videos))
            response = self.youtube.playlistItems().list(
                part="snippet",
                playlistId=playlist_id,
                maxResults=page_size,
                pageToken=page_token,
            ).execute()

            page_videos = []
            for item in response.get("items", []):
                snippet = item["snippet"]
                resource = snippet["resourceId"]
                if resource.get("kind") != "youtube#video":
                    continue
                thumbnails = snippet.get("thumbnails", {})
                thumbnail_url = next(
                    (
                        thumbnails[size]["url"]
                        for size in ("high", "medium", "default")
                        if size in thumbnails
                    ),
                    "",
                )
                page_videos.append(
                    {
                        "video_id": resource["videoId"],
                        "title": snippet.get("title", ""),
                        "description": snippet.get("description", ""),
                        "published_at": snippet.get("publishedAt"),
                        "thumbnail_url": thumbnail_url,
                        "view_count": None,
                        "like_count": None,
                        "comment_count": None,
                    }
                )

            if page_videos:
                video_ids = [video["video_id"] for video in page_videos]
                statistics = self.youtube.videos().list(
                    part="statistics",
                    id=",".join(video_ids),
                ).execute()
                stats_by_id = {
                    item["id"]: item.get("statistics", {})
                    for item in statistics.get("items", [])
                }
                for video in page_videos:
                    values = stats_by_id.get(video["video_id"], {})
                    video["view_count"] = self._optional_int(values.get("viewCount"))
                    video["like_count"] = self._optional_int(values.get("likeCount"))
                    video["comment_count"] = self._optional_int(values.get("commentCount"))

            videos.extend(page_videos)
            page_token = response.get("nextPageToken")
            if not page_token:
                break

        return videos

    @staticmethod
    def _optional_int(value: Any) -> int | None:
        if value in (None, ""):
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None
