export {
  DEFAULT_URL,
  PROTOCOL_VERSION,
  NATIVE_V4_PROTOCOL_VERSION,
  MULTILINGUAL_V2_NATIVE_PROTOCOL_VERSION,
  MULTILINGUAL_V2_LANGUAGE_TAGS,
  NATIVE_V4_SUBPROTOCOL,
  ServerError,
  parseServerMessage,
} from "./types.js";
export type {
  ErrorMessage,
  NativeV4Capability,
  MultilingualV2NativeCapability,
  LanguageConditioning,
  MultilingualV2LanguageTag,
  NativeV4Delta,
  ReadyMessage,
  ServerErrorCode,
  ServerWireMessage,
  Transcript,
  WordInfo,
} from "./types.js";
export { GigasttClient } from "./client.js";
export type {
  ClientHandlers,
  ClientOptions,
  CloseInfo,
  NativeV4Options,
  MultilingualV2NativeOptions,
  PcmData,
  ReconnectOptions,
  WebSocketFactory,
  WebSocketLike,
} from "./client.js";
