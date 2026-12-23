// The background: a faint contour field in a fragment shader. Half resolution, about 24 fps,
// paused in hidden tabs, one still frame under prefers-reduced-motion.

const VERTEX = "attribute vec2 p;void main(){gl_Position=vec4(p,0.,1.);}";
const FRAGMENT = `precision mediump float;uniform vec2 r;uniform float t;
float h(vec2 p){return fract(sin(dot(p,vec2(41.3,289.1)))*4375.5);}
float n(vec2 p){vec2 i=floor(p),f=fract(p);f=f*f*(3.-2.*f);
  return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y);}
void main(){vec2 u=gl_FragCoord.xy/r.y*2.2;float v=n(u+t)+.5*n(u*2.1-t);
  float e=smoothstep(.44,.5,abs(fract(v*7.)-.5));vec3 b=vec3(.082,.094,.102)+.018*n(u*.5);
  gl_FragColor=vec4(b+e*.022+(h(gl_FragCoord.xy)-.5)*.014,1.);}`;

function compile(gl, type, source) {
  const shader = gl.createShader(type);
  gl.shaderSource(shader, source);
  gl.compileShader(shader);
  return shader;
}

export function startGround(canvas, still) {
  const gl = canvas.getContext("webgl", { alpha: false, antialias: false, powerPreference: "low-power" });
  if (!gl) return void (canvas.hidden = true);
  const program = gl.createProgram();
  gl.attachShader(program, compile(gl, gl.VERTEX_SHADER, VERTEX));
  gl.attachShader(program, compile(gl, gl.FRAGMENT_SHADER, FRAGMENT));
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) return void (canvas.hidden = true);
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const position = gl.getAttribLocation(program, "p");
  gl.enableVertexAttribArray(position);
  gl.vertexAttribPointer(position, 2, gl.FLOAT, false, 0, 0);
  const resolution = gl.getUniformLocation(program, "r");
  const time = gl.getUniformLocation(program, "t");

  let last = 0;
  const paint = () => {
    gl.uniform1f(time, last * 0.000012);
    gl.drawArrays(gl.TRIANGLES, 0, 3);
  };
  const resize = () => {
    canvas.width = innerWidth / 2;
    canvas.height = innerHeight / 2;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.uniform2f(resolution, canvas.width, canvas.height);
    paint();
  };
  resize();
  addEventListener("resize", resize);
  if (still) return;
  const frame = (now) => {
    if (!document.hidden && now - last > 42) {
      last = now;
      paint();
    }
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}
