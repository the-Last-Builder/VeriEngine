use std::sync::Arc;

use axum::body::Body;
use axum::http::Request;
use tower::ServiceExt;
use veriengine_contract::{
    History, SimConfig, SimScheduler, plan_per_seq_snapshot_targets, spawn_scheduler,
    spawn_scheduler_with,
};

use super::*;
use crate::{ChatTemplateConfig, ServeConfig, TextFrontend};

fn frontend() -> Arc<TextFrontend> {
    let tokenizer = r#"{"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"c":2},"unk_token":"a"}}"#;
    Arc::new(TextFrontend::from_tokenizer_json(tokenizer, ChatTemplateConfig::default()).unwrap())
}

#[test]
fn tenant_header_takes_precedence_over_request_user() {
    let mut headers = HeaderMap::new();
    headers.insert("x-veriengine-tenant", "team-a".parse().unwrap());
    assert_eq!(extract_tenant_id(&headers, Some("user")).0, "team-a");

    headers.clear();
    assert_eq!(extract_tenant_id(&headers, Some("user")).0, "user");
    assert_eq!(extract_tenant_id(&headers, None), TenantId::default());
}

#[tokio::test]
async fn completions_share_block_aligned_hybrid_checkpoints() {
    for hybrid in [true, false] {
        let mut cfg = SimConfig {
            vocab_size: 3,
            ..SimConfig::default()
        };
        cfg.capabilities.requires_turn_boundaries = hybrid;
        let (tx, rx) = std::sync::mpsc::channel();
        let handle = spawn_scheduler_with(cfg.capabilities.clone(), move |runner| {
            let mut checkpoints = BTreeSet::<Vec<u32>>::new();
            runner.run_with_request_observer(SimScheduler::new(cfg), |req| {
                let prompt = &req.prompt_tokens;
                let hit = checkpoints
                    .iter()
                    .filter(|prefix| prompt.starts_with(prefix) && prefix.len() < prompt.len())
                    .map(Vec::len)
                    .max()
                    .unwrap_or(0);
                if hybrid {
                    for end in plan_per_seq_snapshot_targets(&req.history, prompt.len(), hit, 128) {
                        checkpoints.insert(prompt[..end].to_vec());
                    }
                }
                tx.send((req.history.clone(), hit)).unwrap();
                Ok(())
            });
        });
        let engine = ServeEngine::new(handle, frontend(), ServeConfig::new("test")).unwrap();
        let router = build_router(engine.clone());
        for suffix in [1, 2] {
            // The final full page falls *after* the common prefix and cannot provide this hit.
            let mut prompt = vec![0; 1024];
            prompt.extend([suffix; 256]);
            let body = serde_json::json!({"model":"test", "prompt":prompt, "max_tokens":1});
            let request = Request::post("/v1/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap();
            let response = router.clone().oneshot(request).await.unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let (history, hit) = rx.try_recv().unwrap();
            if hybrid {
                assert_eq!(
                    history,
                    History::Boundary {
                        turn_end_tokens: vec![512, 1024]
                    }
                );
                assert_eq!(hit, if suffix == 1 { 0 } else { 1024 });
            } else {
                assert_eq!(history, History::Flat);
            }
        }
        engine.shutdown().await;
    }
}

#[tokio::test]
async fn reset_cache_requires_admin_and_a_loopback_transport_peer() {
    for enabled in [false, true] {
        let handle = spawn_scheduler(SimScheduler::new(SimConfig::default()));
        let engine = ServeEngine::new(
            handle,
            frontend(),
            ServeConfig::new("test").with_enable_admin(enabled),
        )
        .unwrap();
        let router = build_router(engine.clone());
        for (peer, expected) in [
            (None, StatusCode::FORBIDDEN),
            (Some("192.0.2.1:443"), StatusCode::FORBIDDEN),
            // Local callers reach the handler; a CPU scheduler has no attached GPU controller.
            (Some("127.0.0.1:443"), StatusCode::SERVICE_UNAVAILABLE),
            (Some("[::1]:443"), StatusCode::SERVICE_UNAVAILABLE),
        ] {
            let mut request = Request::post("/admin/reset_cache")
                .header("x-forwarded-for", "127.0.0.1")
                .body(Body::empty())
                .unwrap();
            if let Some(peer) = peer {
                request
                    .extensions_mut()
                    .insert(ConnectInfo(peer.parse::<SocketAddr>().unwrap()));
            }
            let response = router.clone().oneshot(request).await.unwrap();
            assert_eq!(
                response.status(),
                if enabled {
                    expected
                } else {
                    StatusCode::NOT_FOUND
                }
            );
        }
        engine.shutdown().await;
    }
}
