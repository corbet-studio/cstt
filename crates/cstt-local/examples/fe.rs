use ort::session::Session;
use ort::value::Tensor;
fn t(shape: &[usize], d: Vec<f32>) -> Tensor<f32> { Tensor::from_array((shape.to_vec(), d)).unwrap() }
fn main() {
    let env = ort::environment::init().with_name("fe").build().unwrap();
    let dir = "models/moonshine-tiny-streaming-de-26_11_07";
    let mut fe = Session::builder(&env).unwrap().commit_from_file(format!("{dir}/frontend.model.ort")).unwrap();
    let mut w = Session::builder(&env).unwrap().commit_from_file(format!("{dir}/frontend.weights.ort")).unwrap();
    let none: Vec<(std::borrow::Cow<str>, ort::session::SessionInputValue)> = Vec::new();
    let outs = w.run(none).unwrap();
    let mut weights = Vec::new();
    for (n, v) in outs.iter() { let (s, d) = v.try_extract_tensor::<f32>().unwrap(); weights.push((n.to_string(), s.iter().map(|&x| x as usize).collect::<Vec<_>>(), d.to_vec())); }
    drop(outs);
    let (mut sb, mut sl, mut c1, mut c2, mut fc) = (vec![0f32; 79], 0i64, vec![0f32; 320 * 4], vec![0f32; 640 * 4], 0i64);
    for chunk in [1600usize, 1600, 800, 2400, 1280, 1280, 6400, 1600] {
        let pcm: Vec<f32> = (0..chunk).map(|i| 0.1 * (i as f32 * 0.05).sin()).collect();
        let mut inputs: Vec<(std::borrow::Cow<str>, ort::session::SessionInputValue)> = ort::inputs![
            "audio_chunk" => t(&[1, chunk], pcm),
            "sample_buffer" => t(&[1, 79], sb.clone()),
            "sample_len" => Tensor::from_array((vec![1usize], vec![sl])).unwrap(),
            "conv1_buffer" => t(&[1, 320, c1.len() / 320], c1.clone()),
            "conv2_buffer" => t(&[1, 640, c2.len() / 640], c2.clone()),
            "frame_count" => Tensor::from_array((vec![1usize], vec![fc])).unwrap(),
        ];
        for (n, s, d) in &weights { inputs.push((n.clone().into(), t(s, d.clone()).into())); }
        let out = fw(&mut fe, inputs);
        match out {
            Ok(o) => {
                let f = o["features"].try_extract_tensor::<f32>().unwrap();
                let s1 = o["conv1_buffer_out"].try_extract_tensor::<f32>().unwrap();
                let s2 = o["conv2_buffer_out"].try_extract_tensor::<f32>().unwrap();
                println!("chunk {chunk}: features {:?} conv1 {:?} conv2 {:?} sample_len {:?} fc {:?}", f.0, s1.0, s2.0, o["sample_len_out"].try_extract_tensor::<i64>().unwrap().1, o["frame_count_out"].try_extract_tensor::<i64>().unwrap().1);
                sb = o["sample_buffer_out"].try_extract_tensor::<f32>().unwrap().1.to_vec();
                sl = o["sample_len_out"].try_extract_tensor::<i64>().unwrap().1[0];
                c1 = s1.1.to_vec(); c2 = s2.1.to_vec();
                fc = o["frame_count_out"].try_extract_tensor::<i64>().unwrap().1[0];
            }
            Err(e) => { println!("chunk {chunk}: ERR {e}"); break; }
        }
    }
}
fn fw<'s>(s: &'s mut Session, i: Vec<(std::borrow::Cow<'_, str>, ort::session::SessionInputValue<'_>)>) -> Result<ort::session::SessionOutputs<'s>, String> { s.run(i).map_err(|e| e.to_string()) }
